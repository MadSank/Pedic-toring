"""The memory-light route must agree with the original pandas route."""

import io
import tarfile
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.data.compact import build_features, combine, from_dataframe, parse_consensus_bytes, read_archive
from src.data.parser import parse_consensus_file
from src.data.synthetic import generate_synthetic_relay_timeline
from src.features.builder import build_feature_matrix
from src.features.labels import generate_departure_labels
from src.models.trainer import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def timeline():
    # Crosses the hour with no consensus (16 July 19:00) and is long enough to fill the 7-day window.
    df = generate_synthetic_relay_timeline(num_relays=60, num_hours=260, start_time=datetime(2026, 7, 10), simulate_missing_hour=False)
    df = df[df["consensus_hour"] != pd.Timestamp("2026-07-16 19:00:00")]
    return df.sort_values(["consensus_hour", "fingerprint"]).reset_index(drop=True)


def test_same_features_and_labels(timeline):
    old = pd.concat([build_feature_matrix(timeline), generate_departure_labels(timeline)], axis=1)
    new = build_features(from_dataframe(timeline))
    assert (old["consensus_hour"].to_numpy() == new["consensus_hour"].to_numpy()).all()
    for column in FEATURE_COLUMNS + ["label_6h", "label_24h", "censored_6h", "censored_24h"]:
        np.testing.assert_allclose(old[column].to_numpy(float), new[column].to_numpy(float),
                                   rtol=1e-6, err_msg=column)


def _document(relays):
    lines = ["network-status-version 3", "vote-status consensus", "consensus-method 34",
             "valid-after 2026-07-01 00:00:00", "fresh-until 2026-07-01 01:00:00",
             "valid-until 2026-07-01 03:00:00", "voting-delay 300 300",
             "known-flags Exit Fast Guard Running Stable Valid"]
    for name, identity, flags, weight in relays:
        lines += [f"r {name} {identity} AAAAAAAAAAAAAAAAAAAAAAAAAAA 2038-01-01 00:00:00 10.0.0.1 9001 0",
                  "a [2001:db8::1]:9001", f"s {flags}", "v Tor 0.4.8.1", "pr Cons=1", weight, "p reject 1-65535"]
    return ("\n".join(lines) + "\ndirectory-footer\n").encode()


RELAYS = [
    ("one", "AAAAAAAAAAAAAAAAAAAAAAAAAAA", "Exit Fast Running Stable Valid", "w Bandwidth=500"),
    ("two", "AQEBAQEBAQEBAQEBAQEBAQEBAQA", "Running Valid", "w Bandwidth=20 Unmeasured=1"),
]


def test_reads_the_same_entries_as_stem(tmp_path):
    path = tmp_path / "2026-07-01-00-00-00-consensus"
    path.write_bytes(_document(RELAYS))
    expected = parse_consensus_file(path)
    ids, bandwidth, flags = parse_consensus_bytes(path.read_bytes())
    assert len(expected) == 2
    assert [i.ljust(20, b"\0").hex().upper() for i in ids.tolist()] == [e["fingerprint"] for e in expected]
    assert bandwidth.tolist() == [e["bandwidth"] for e in expected]
    assert [bool(f & 1) for f in flags] == [e["flag_stable"] for e in expected]
    assert [bool(f & 4) for f in flags] == [e["flag_exit"] for e in expected]


def test_reads_an_archive_without_unpacking(tmp_path):
    path = tmp_path / "consensuses-2026-07.tar.xz"
    with tarfile.open(path, "w:xz") as tar:
        for h in range(3):
            body = _document(RELAYS[:1] if h == 1 else RELAYS)
            info = tarfile.TarInfo(f"consensuses-2026-07/01/2026-07-01-0{h}-00-00-consensus")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    data = combine([read_archive(path)])
    assert len(data["names"]) == 2 and data["relay"].tolist() == [0, 0, 0, 1, 1]
    assert np.diff(data["hour"]).tolist() == [1, 1, -2, 2]
