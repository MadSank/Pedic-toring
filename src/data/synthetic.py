"""Synthetic demonstration mode generator producing realistic relay timelines with clear provenance labeling."""

import hashlib
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd

from src.utils.provenance import create_provenance_record

logger = logging.getLogger(__name__)


def generate_synthetic_relay_timeline(
    num_relays: int = 200,
    num_hours: int = 168,  # 7 days of hourly consensus snapshots
    start_time: datetime = datetime(2026, 7, 1, 0, 0, 0),
    random_seed: int = 42,
    simulate_missing_hour: bool = True,
) -> pd.DataFrame:
    """
    Generates a synthetic Tor relay timeline for offline demonstrations.
    
    CRITICAL: Every record includes `data_source = 'synthetic'` to prevent
    any silent confusion or accidental mixing with genuine Tor CollecTor data.
    
    Relay profiles:
    - 50% Stable/Core: ~98% availability, high bandwidth, Stable & Guard flags
    - 30% Standard: ~85% availability, moderate bandwidth, intermittent restarts
    - 20% Flapping/Volatile: ~50% availability, lower bandwidth, frequent departures
    """
    rng = np.random.default_rng(random_seed)
    
    # Generate deterministic 40-char uppercase hex fingerprints
    relays = []
    for i in range(num_relays):
        fp = hashlib.sha1(f"synthetic-relay-{i}".encode("utf-8")).hexdigest().upper()
        nickname = f"SyntheticRelay{i:03d}"
        
        # Assign relay category
        cat_rand = rng.random()
        if cat_rand < 0.50:
            category = "core"
            base_bw = int(rng.lognormal(mean=9.5, sigma=0.8))  # ~10,000 - 50,000 KB/s
            avail_prob = 0.98
            is_guard_eligible = rng.random() < 0.70
            is_exit_eligible = rng.random() < 0.20
        elif cat_rand < 0.80:
            category = "standard"
            base_bw = int(rng.lognormal(mean=8.0, sigma=0.8))  # ~2,000 - 15,000 KB/s
            avail_prob = 0.85
            is_guard_eligible = rng.random() < 0.30
            is_exit_eligible = rng.random() < 0.30
        else:
            category = "flapping"
            base_bw = int(rng.lognormal(mean=6.5, sigma=0.8))  # ~500 - 3,000 KB/s
            avail_prob = 0.50
            is_guard_eligible = False
            is_exit_eligible = rng.random() < 0.40
            
        relays.append({
            "fingerprint": fp,
            "nickname": nickname,
            "category": category,
            "base_bw": max(base_bw, 100),
            "avail_prob": avail_prob,
            "is_guard_eligible": is_guard_eligible,
            "is_exit_eligible": is_exit_eligible,
        })
        
    records: List[Dict[str, Any]] = []
    
    # Missing hour index to simulate missing consensus
    missing_hour_idx = num_hours // 2 if simulate_missing_hour else -1
    missing_hour_dt = start_time + timedelta(hours=missing_hour_idx) if simulate_missing_hour else None

    # Track presence state and session length across time
    relay_states = {r["fingerprint"]: {"is_online": True, "session": 0} for r in relays}
    
    for h in range(num_hours):
        current_time = start_time + timedelta(hours=h)
        
        # Simulate missing consensus hour (e.g. hour 84)
        if h == missing_hour_idx:
            logger.info(f"Simulating missing consensus at {current_time}")
            continue
            
        for r in relays:
            fp = r["fingerprint"]
            state = relay_states[fp]
            
            # Markovian state transition for presence
            if state["is_online"]:
                # Chance of dropping offline
                stay_online = rng.random() < r["avail_prob"]
                is_present = stay_online
            else:
                # Chance of recovering online
                recovery_prob = 0.60 if r["category"] == "core" else (0.40 if r["category"] == "standard" else 0.20)
                is_present = rng.random() < recovery_prob
                
            if is_present:
                state["is_online"] = True
                state["session"] += 1
                
                # Jitter bandwidth slightly around base
                bw_jitter = rng.normal(loc=1.0, scale=0.05)
                bw = int(max(r["base_bw"] * bw_jitter, 20))
                
                # Flag assignment based on session stability
                flag_stable = (state["session"] >= 24) and (r["category"] != "flapping")
                flag_guard = r["is_guard_eligible"] and flag_stable
                flag_exit = r["is_exit_eligible"]
                flag_fast = bw >= 1000
                flag_running = True
                flag_valid = True
                
                records.append({
                    "fingerprint": fp,
                    "nickname": r["nickname"],
                    "consensus_hour": current_time,
                    "bandwidth": bw,
                    "flag_stable": flag_stable,
                    "flag_guard": flag_guard,
                    "flag_exit": flag_exit,
                    "flag_fast": flag_fast,
                    "flag_running": flag_running,
                    "flag_valid": flag_valid,
                    "address": f"198.51.100.{(int(fp[:2], 16) % 254) + 1}",
                    "or_port": 9001,
                    "data_source": "synthetic",  # MANDATORY explicit label
                })
            else:
                state["is_online"] = False
                state["session"] = 0

    df = pd.DataFrame(records)
    if not df.empty:
        df["consensus_hour"] = pd.to_datetime(df["consensus_hour"])
        df["bandwidth"] = df["bandwidth"].astype("int32")
        df.sort_values(by=["consensus_hour", "fingerprint"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        
    return df


def generate_and_cache_synthetic_timeline(
    target_dir: Path = Path("data/synthetic"),
    num_relays: int = 200,
    num_hours: int = 168,
    random_seed: int = 42,
) -> Path:
    """
    Generates synthetic dataset, saves to Parquet and generates provenance record.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = target_dir / "synthetic_timeline.parquet"
    out_provenance = target_dir / "provenance.json"
    
    logger.info("Generating synthetic relay timeline...")
    df = generate_synthetic_relay_timeline(
        num_relays=num_relays,
        num_hours=num_hours,
        random_seed=random_seed,
    )
    
    df.to_parquet(out_parquet, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"Saved synthetic dataset to {out_parquet} ({len(df):,} records).")
    
    prov = create_provenance_record(
        data_source="synthetic",
        df=df,
        random_seed=random_seed,
        config_dict={"num_relays": num_relays, "num_hours": num_hours},
    )
    prov.save(out_provenance)
    logger.info(f"Saved synthetic provenance to {out_provenance}.")
    
    return out_parquet
