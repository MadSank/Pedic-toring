"""Project-wide constants matching the research paper."""

HORIZONS = [6, 24]
ALPHA_VALUES = [0, 1, 2, 4, 8, 16, 32]
PRIMARY_ALPHA_VALUES = [4, 8, 16, 32]

RANDOM_SEED = 42

COLLECTOR_BASE_URL = "https://collector.torproject.org/archive/relay-descriptors/consensuses/"
TARGET_MONTHS = ["2026-07", "2026-08"]

# 62 days in July (31) + August (31) = 62 * 24 = 1488 hours
EXPECTED_CONSENSUSES = 1488
# The paper reports 1,487 available hourly consensuses after accounting for 1 missing consensus
EXPECTED_AVAILABLE_CONSENSUSES = 1487
REPORTED_DISTINCT_RELAYS = 13429

# Paper Table 1 & Table 2 validation targets (for reference & discrepancy tracking only, never hardcoded into outputs)
PAPER_REFERENCE_METRICS = {
    "rq1": {
        6: {
            "hgb_pr_auc": 0.380,
            "stable_pr_auc": 0.069,
        },
        24: {
            "hgb_pr_auc": 0.327,
            "stable_pr_auc": 0.130,
        },
    },
    "rq2": {
        6: {
            "bandwidth_only_failure": 0.0386,
            "stable_only_failure": 0.0336,
            "risk_alpha_4_failure": 0.0329,
            "risk_alpha_8_failure": 0.0314,
            "risk_alpha_16_failure": 0.0291,
            "risk_alpha_32_failure": 0.0251,
        },
        24: {
            "bandwidth_only_failure": 0.1326,
            "stable_only_failure": 0.1243,
            "risk_alpha_4_failure": 0.1103,
            "risk_alpha_8_failure": 0.0972,
            "risk_alpha_16_failure": 0.0772,
            "risk_alpha_32_failure": 0.0548,
        },
    },
}
