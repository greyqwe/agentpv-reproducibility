"""Generate memo Table 2 episodes without altering the October 12 pilot data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.constants import CLASS_MAPPING, FEATURE_COLUMNS

OUTPUT = ROOT / "data" / "phase2_design_v2"
SEED = 20261012
LENGTH = 140
ONSETS = {1: 28, 2: 30, 3: 24, 4: 32, 5: 26, 9: 30, 10: 25, 11: 29}
PREEXISTING = {6, 8}
NORMAL = {0, 7}
RECOVERIES = {1: 20, 5: 18, 10: 16}
SPLIT_COUNTS = {"train": 3, "val": 1, "test": 1}


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _baseline(system: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    t = np.linspace(0, 1, LENGTH)
    if system == "PV":
        daylight = np.maximum(0, np.sin(np.pi * (t + 0.10)))
        irradiance = np.maximum(0, 850 * daylight + rng.normal(0, 7, LENGTH))
        temperature = 24 + 18 * daylight + rng.normal(0, 0.5, LENGTH)
        voltage = 395 - 0.35 * (temperature - 25) + rng.normal(0, 1.8, LENGTH)
        current = np.maximum(0, irradiance / 850 * 12 + rng.normal(0, 0.12, LENGTH))
        soc = np.zeros(LENGTH)
        resistance = np.zeros(LENGTH)
        capacity = np.zeros(LENGTH)
    else:
        irradiance = np.zeros(LENGTH)
        current = 22 * np.sin(4 * np.pi * t) + rng.normal(0, 0.35, LENGTH)
        soc = np.clip(72 - np.cumsum(current) / 600, 20, 95)
        resistance = 0.05 + rng.normal(0, 0.00035, LENGTH)
        capacity = 100 + rng.normal(0, 0.18, LENGTH)
        temperature = 26 + 0.06 * np.abs(current) + rng.normal(0, 0.22, LENGTH)
        voltage = 51.2 - current * resistance + rng.normal(0, 0.07, LENGTH)
    return dict(zip(FEATURE_COLUMNS, [irradiance, temperature, voltage, current,
                                      voltage * current, soc, resistance, capacity]))


def _profile(class_id: int) -> np.ndarray:
    step = np.arange(LENGTH)
    if class_id in NORMAL:
        return np.zeros(LENGTH)
    if class_id in PREEXISTING:
        return np.ones(LENGTH)
    onset = ONSETS[class_id]
    duration = {1: 20, 2: 34, 3: 20, 4: 1, 5: 18, 9: 45, 10: 45, 11: 35}[class_id]
    strength = np.clip((step - onset + 1) / duration, 0, 1)
    if class_id in RECOVERIES:
        strength *= np.clip((100 + RECOVERIES[class_id] - step) / RECOVERIES[class_id], 0, 1)
    return strength


def _apply_design(class_id: int, data: dict[str, np.ndarray], strength: np.ndarray) -> None:
    step = np.arange(LENGTH)
    if class_id == 1:  # shading: uneven current loss, later recovery
        ripple = 0.04 * np.sin(step * 0.7) ** 2
        data["current"] *= 1 - (0.28 + ripple) * strength
    elif class_id == 2:  # soiling: smooth persistent loss
        data["current"] *= 1 - 0.30 * strength
    elif class_id == 3:  # bypass diode: larger voltage than current effect
        data["voltage"] *= 1 - 0.20 * strength
        data["current"] *= 1 - 0.04 * strength
    elif class_id == 4:  # string disconnection: abrupt current loss
        data["current"] *= 1 - 0.62 * strength
    elif class_id == 5:  # inverter: AC delivery loss despite DC measurements
        data["voltage"] *= 1 - 0.03 * strength
    elif class_id == 6:  # accelerated pre-existing degradation proxy
        data["voltage"] *= 0.93
        data["current"] *= 0.88
    elif class_id == 8:  # capacity fade present before observation
        data["capacity"] *= 0.78
        data["soc"] = np.clip(72 - np.cumsum(data["current"]) / (600 * 0.78), 20, 95)
    elif class_id == 9:  # resistance increase and related voltage sag/heating
        data["internal_resistance"] *= 1 + 1.5 * strength
        data["voltage"] -= np.abs(data["current"]) * 0.05 * strength
        data["temperature"] += 0.14 * np.abs(data["current"]) * strength
    elif class_id == 10:  # thermal rise and cooling recovery
        data["temperature"] += 29 * strength
        data["internal_resistance"] *= 1 + 0.30 * strength
    elif class_id == 11:  # pack-level imbalance proxy, no cell claim
        data["voltage"] += 2.5 * np.sin(step * 0.36) * strength
        data["internal_resistance"] *= 1 + 0.15 * strength
    data["power"] = data["voltage"] * data["current"]
    if class_id == 5:
        data["power"] *= 1 - 0.72 * strength


def make_episode(class_id: int, split: str, index: int) -> dict:
    name = CLASS_MAPPING[class_id]
    system = "PV" if name.startswith("PV_") else "BESS"
    seed = SEED + class_id * 100 + {"train": 0, "val": 20, "test": 40}[split] + index
    rng = np.random.default_rng(seed)
    data = _baseline(system, rng)
    _apply_design(class_id, data, _profile(class_id))
    onset = ONSETS.get(class_id)
    window_start = onset - 10 if onset is not None else 45
    first = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=class_id * 10 + index)
    episode_id = f"p2-{split}-{class_id:02d}-{index:02d}"
    steps = []
    for step in range(LENGTH):
        row = {feature: float(data[feature][step]) for feature in FEATURE_COLUMNS}
        row.update(timestamp=(first + timedelta(minutes=5 * step)).isoformat(), step=step)
        steps.append(row)
    return {
        "schema_version": "2.1", "dataset_version": "phase2-design-v2-2026-10-19",
        "episode_id": episode_id, "device_id": f"{system.lower()}-{split}-{class_id:02d}-{index:02d}",
        "split": split, "class_id": class_id, "fault_class": name, "system_type": system,
        "length": LENGTH, "sample_interval_minutes": 5,
        "fault_onset_step": onset,
        "preexisting_fault": class_id in PREEXISTING,
        "pilot_window_start": window_start, "pilot_window_end_exclusive": window_start + 50,
        "pilot_window_basis": "onset_minus_10_to_plus_39" if onset is not None else "full_episode_steps_45_to_94_no_onset",
        "recovery_start_step": 100 if class_id in RECOVERIES else None,
        "recovery_duration_steps": RECOVERIES.get(class_id),
        "recovery_in_primary_pilot": False,
        "generator_seed": seed, "steps": steps,
    }


def generate() -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for split, count in SPLIT_COUNTS.items():
        for class_id in sorted(CLASS_MAPPING):
            for index in range(count):
                episode = make_episode(class_id, split, index)
                episode["episode_hash"] = digest(episode)
                path = OUTPUT / split / f"{episode['episode_id']}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(episode, indent=2), encoding="utf-8")
                records.append({key: episode[key] for key in
                                ("episode_id", "device_id", "split", "class_id", "fault_class", "episode_hash")})
    manifest = {
        "schema_version": "2.1", "dataset_version": "phase2-design-v2-2026-10-19",
        "source_design": "AgentPV Revision Memo Final 3 Table 2 and Execution Plan Phase 2",
        "fixture_status": "candidate_design_corrected_before_freeze",
        "generator_seed": SEED, "episode_length": LENGTH,
        "split_policy": "device-and-episode grouped before window extraction",
        "split_counts_per_class": SPLIT_COUNTS, "feature_order": FEATURE_COLUMNS,
        "episodes": records,
    }
    manifest["manifest_hash"] = digest(manifest)
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = generate()
    print(json.dumps({"episodes": len(result["episodes"]), "manifest_hash": result["manifest_hash"]}, indent=2))
