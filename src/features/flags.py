"""Relay flag extraction and binary indicator features."""

import pandas as pd


def compute_flag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts binary indicator features from consensus flag columns.
    
    Returns DataFrame with:
    - flag_stable (int8: 0 or 1)
    - flag_guard (int8: 0 or 1)
    - flag_exit (int8: 0 or 1)
    - flag_fast (int8: 0 or 1)
    - flag_running (int8: 0 or 1)
    - flag_valid (int8: 0 or 1)
    """
    flag_cols = [
        "flag_stable",
        "flag_guard",
        "flag_exit",
        "flag_fast",
        "flag_running",
        "flag_valid",
    ]
    
    result = pd.DataFrame(index=df.index)
    for col in flag_cols:
        if col in df.columns:
            result[col] = df[col].astype(bool).astype("int8")
        else:
            result[col] = 0
            
    return result
