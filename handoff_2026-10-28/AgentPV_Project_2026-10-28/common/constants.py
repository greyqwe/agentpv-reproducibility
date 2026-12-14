"""Shared domain and runtime constants used across AgentPV."""

CLASS_MAPPING = {
    0: "PV_Normal",
    1: "PV_PartialShading",
    2: "PV_Soiling",
    3: "PV_BypassDiodeFault",
    4: "PV_StringDisconnection",
    5: "PV_InverterFault",
    6: "PV_Degradation",
    7: "BESS_Normal",
    8: "BESS_CapacityFade",
    9: "BESS_ResistanceIncrease",
    10: "BESS_ThermalAnomaly",
    11: "BESS_CellImbalance",
}

CLASS_NAME_TO_ID = {name: class_id for class_id, name in CLASS_MAPPING.items()}

PV_FAULTS = [name for name in CLASS_MAPPING.values() if name.startswith("PV_")]
BESS_FAULTS = [name for name in CLASS_MAPPING.values() if name.startswith("BESS_")]

FEATURE_COLUMNS = [
    "irradiance",
    "temperature",
    "voltage",
    "current",
    "power",
    "soc",
    "internal_resistance",
    "capacity",
]

SYSTEM_TYPES = ["PV", "BESS"]

DEFAULT_ALERT_HISTORY_LIMIT = 1000
DEFAULT_HISTORY_QUERY_LIMIT = 10
DEFAULT_AGENT_TIMEOUT_SECONDS = 4.5
DEFAULT_HTTP_TIMEOUT_SECONDS = 5
DEMO_LLM_TIMEOUT_SECONDS = 15
DASHBOARD_REQUEST_TIMEOUT_SECONDS = 30

RANDOM_SEED = 42
WINDOW_SIZE = 50
DATASET_STEP = 10
TARGET_SEQUENCES_PER_CLASS = 4200
