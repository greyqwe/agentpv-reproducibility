"""Severity policy shared by inference and training without a torch dependency."""

CRITICAL_CLASS_IDS = {3, 4, 5, 10}
WARNING_CLASS_IDS = {1, 2, 8, 9, 11}
NORMAL_CLASS_IDS = {0, 7}
MIN_ACTIONABLE_CONFIDENCE = 0.55


def get_severity_from_prediction(class_id, confidence):
    """Preserve the existing severity policy."""
    if class_id in NORMAL_CLASS_IDS:
        return "monitor"
    if confidence < MIN_ACTIONABLE_CONFIDENCE:
        return "monitor"
    if class_id in CRITICAL_CLASS_IDS:
        return "critical"
    if class_id in WARNING_CLASS_IDS:
        return "warning"
    return "monitor"
