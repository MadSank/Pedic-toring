"""Memory-light route from CollecTor archives to the study's features and labels.

The pandas route in ``cache.py`` and ``features/`` keeps about 10 million rows of Python strings in
memory and needs 8-16 GB. This one reads the archives as a stream, stores each relay as a number and
each hour as an offset, and needs about 2 GB. ``tests/test_compact.py`` checks that both give the
same features and labels.
"""

import base64
import re
import tarfile
from pathlib import Path
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.parser import parse_timestamp_from_filename

FLAGS = ["stable", "guard", "exit", "fast", "running", "valid"]
SPAN = 1 << 16  # larger than any hour offset plus horizon

_ENTRY = re.compile(
    rb"^r \S+ (\S+) [^\n]*\n(?:(?!r |s |w |directory-footer)[^\n]*\n)*"
    rb"s([^\n]*)\n(?:(?!r |s |w |directory-footer)[^\n]*\n)*"
    rb"(?:w Bandwidth=(\d+))?",
    re.M,
)


def parse_consensus_bytes(raw: bytes) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (20-byte relay identities, bandwidths, flag bits) for one consensus document."""
    ids, bandwidth, bits = [], [], []
    names = [f.capitalize().encode() for f in FLAGS]
    seen: Dict[bytes, int] = {}
    for identity, flags, bw in _ENTRY.findall(raw.replace(b"\r\n", b"\n")):
        if flags not in seen:
            present = set(flags.split())
            seen[flags] = sum(1 << k for k, name in enumerate(names) if name in present)
        ids.append(base64.b64decode(identity + b"="))
        bandwidth.append(int(bw) if bw else 0)
        bits.append(seen[flags])
    return np.array(ids, dtype="S20"), np.array(bandwidth, "int32"), np.array(bits, "uint8")


def read_archive(path: Path) -> Dict[str, np.ndarray]:
    """Read one monthly archive without unpacking it to disk."""
    index: Dict[bytes, int] = {}
    relay, hour, bandwidth, flags = [], [], [], []
    with tarfile.open(path, "r|xz") as tar:
        for member in tar:
            stamp = parse_timestamp_from_filename(member.name)
            if not member.isfile() or stamp is None:
                continue
            raw = tar.extractfile(member).read()
            # Pad to 20 bytes: numpy drops trailing zero bytes from fixed-width strings.
            ids, bw, bits = parse_consensus_bytes(raw)
            if len(ids) != len(re.findall(rb"^r ", raw, re.M)):
                raise ValueError(f"{member.name}: some relay entries were not understood")
            relay.append(np.array([index.setdefault(i.ljust(20, b"\0"), len(index)) for i in ids.tolist()], "int32"))
            hour.append(np.full(len(ids), pd.Timestamp(stamp).value // 3_600_000_000_000, "int32"))
            bandwidth.append(bw)
            flags.append(bits)
    names = np.array([i.hex().upper() for i in index])
    return dict(names=names, relay=np.concatenate(relay), hour=np.concatenate(hour),
                bandwidth=np.concatenate(bandwidth), flags=np.concatenate(flags))


def combine(parts: Iterable[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Join months, number relays in fingerprint order, and sort by relay then hour."""
    parts = list(parts)
    names = np.unique(np.concatenate([p["names"] for p in parts]))
    relay = np.concatenate([np.searchsorted(names, p["names"]).astype("int32")[p["relay"]] for p in parts])
    hour = np.concatenate([p["hour"] for p in parts])
    order = np.lexsort((hour, relay))
    return dict(names=names, relay=relay[order], hour=hour[order],
                bandwidth=np.concatenate([p["bandwidth"] for p in parts])[order],
                flags=np.concatenate([p["flags"] for p in parts])[order])


def from_dataframe(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The compact form of a parsed timeline, used by the tests."""
    names, relay = np.unique(df["fingerprint"].to_numpy(str), return_inverse=True)
    hour = (pd.to_datetime(df["consensus_hour"]).to_numpy("datetime64[h]").astype("int64")).astype("int32")
    flags = sum(df[f"flag_{f}"].to_numpy(bool).astype("uint8") << k for k, f in enumerate(FLAGS))
    return combine([dict(names=names, relay=relay.astype("int32"), hour=hour,
                         bandwidth=df["bandwidth"].to_numpy("int32"), flags=flags.astype("uint8"))])


def build_features(
    data: Dict[str, np.ndarray],
    horizons: Sequence[int] = (6, 24),
    missing_hours: Iterable[pd.Timestamp] = (pd.Timestamp("2026-07-16 19:00:00"),),
) -> pd.DataFrame:
    """Same columns and values as ``build_feature_matrix`` plus ``generate_departure_labels``.

    Rows come back sorted by hour, then relay. ``relay`` is a number and ``consensus_hour`` a timestamp.
    """
    start = int(data["hour"].min())
    relay, hour = data["relay"].astype("int64"), data["hour"].astype("int64") - start
    n, last = len(relay), int(hour.max())
    row = np.arange(n)
    key = relay * SPAN + hour  # sorted, so every window becomes two binary searches

    published = np.zeros(last + 1, "int64")
    published[np.unique(hour)] = 1
    up_to = np.concatenate([[0], np.cumsum(published)])  # up_to[h] = consensuses before hour h
    missing = np.zeros(last + 1, bool)
    for stamp in missing_hours:
        offset = pd.Timestamp(stamp).value // 3_600_000_000_000 - start
        if 0 <= offset <= last:
            missing[offset] = True

    first = np.r_[True, relay[1:] != relay[:-1]]
    gap = np.r_[0, np.diff(hour)]
    continuous = ~first & ((gap == 1) | ((gap == 2) & missing[np.maximum(hour - 1, 0)]))
    session_start = np.maximum.accumulate(np.where(~continuous, row, 0))
    relay_start = np.maximum.accumulate(np.where(first, row, 0))
    sessions = np.cumsum(~continuous)

    out = {
        "relay": relay.astype("int32"),
        "session_length": (row - session_start + 1).astype("float32"),
        "time_since_first_seen": (hour - hour[relay_start]).astype("float32"),
        "restart_count": (sessions - sessions[relay_start]).astype("float32"),
    }

    oldest = np.maximum(hour - 167, 0)
    seen = row - np.searchsorted(key, relay * SPAN + oldest) + 1
    out["availability_7d"] = np.clip(seen / (up_to[hour + 1] - up_to[oldest]), 0, 1).astype("float32")

    bw = data["bandwidth"].astype("float64")
    before = hour - 24
    before = np.where((before >= 0) & missing[np.maximum(before, 0)], before - 1, before)
    at = np.minimum(np.searchsorted(key, relay * SPAN + np.maximum(before, 0)), n - 1)
    found = (before >= 0) & (key[at] == relay * SPAN + before)
    past = np.where(found, bw[at], np.nan)
    out["bw"] = bw.astype("float32")
    out["bw_delta_24h"] = (bw - past).astype("float32")
    out["bw_relative_delta_24h"] = np.divide(bw - past, past, out=np.full(n, np.nan), where=past > 0).astype("float32")
    for k, flag in enumerate(FLAGS):
        out[f"flag_{flag}"] = ((data["flags"] >> k) & 1).astype("float32")

    for h in horizons:
        present = np.searchsorted(key, key + h, side="right") - row - 1
        end = np.minimum(hour + h, last)
        expected = up_to[end + 1] - up_to[hour + 1]
        censored = hour + h > last
        out[f"label_{h}h"] = np.where(censored, np.nan, present != expected).astype("float32")
        out[f"censored_{h}h"] = censored

    order = np.lexsort((relay, hour))
    stamps = pd.to_datetime(hour[order] + start, unit="h")
    frame = pd.DataFrame({name: values[order] for name, values in out.items()}, copy=False)
    frame.insert(1, "consensus_hour", stamps)
    return frame
