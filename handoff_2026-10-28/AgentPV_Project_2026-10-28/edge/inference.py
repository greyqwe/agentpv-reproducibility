"""Edge inference module with ONNX Runtime as the primary deployment path."""
import json
import hashlib
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.append(str(Path(__file__).parent.parent))
from common.severity import get_severity_from_prediction
from common.constants import FEATURE_COLUMNS, WINDOW_SIZE


SENSOR_UNITS = {
    "irradiance": "W/m2",
    "temperature": "degC",
    "voltage": "V",
    "current": "A",
    "power": "W",
    "soc": "percent",
    "internal_resistance": "ohm",
    "capacity": "Ah",
}


class EdgeInferenceEngine:
    def __init__(self, model_path=None):
        project_root = Path(__file__).parent.parent
        self.backend = "unknown"
        self.onnx_session = None
        self.model = None
        self.device = "cpu"

        if model_path is None:
            onnx_path = project_root / "models" / "model.onnx"
            torchscript_path = project_root / "models" / "model.pt"
            pytorch_path = project_root / "models" / "best_model.pth"
        else:
            model_path = Path(model_path)
            onnx_path = model_path if model_path.suffix == ".onnx" else None
            torchscript_path = model_path if model_path.suffix == ".pt" else None
            pytorch_path = model_path if model_path.suffix == ".pth" else None

        self.scaler_mean = None
        self.scaler_std = None
        if model_path is not None:
            scaler_path = model_path.with_suffix(".scaler.json")
            if scaler_path.exists():
                scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
                self.scaler_mean = np.asarray(scaler["mean"], dtype=np.float32)
                self.scaler_std = np.asarray(scaler["std"], dtype=np.float32)

        if onnx_path and onnx_path.exists():
            try:
                self.onnx_session = ort.InferenceSession(
                    str(onnx_path),
                    providers=["CPUExecutionProvider"],
                )
                self.backend = "onnxruntime"
                print("Loaded ONNX model from", onnx_path)
            except Exception as exc:
                print(f"Failed to load ONNX model: {exc}")
                warnings.warn("Falling back to TorchScript/PyTorch model")

        if self.onnx_session is None and torchscript_path and torchscript_path.exists():
            try:
                import torch

                self.model = torch.jit.load(str(torchscript_path), map_location="cpu")
                self.backend = "torchscript"
                print("Loaded TorchScript model from", torchscript_path)
            except Exception as exc:
                print(f"Failed to load TorchScript model: {exc}")
                warnings.warn("Falling back to PyTorch model")

        if self.onnx_session is None and self.model is None and pytorch_path and pytorch_path.exists():
            import torch
            from edge.model import FaultClassifier1DCNN

            loaded_model = FaultClassifier1DCNN(
                input_channels=8,
                num_classes=12,
                sequence_length=50,
            )
            loaded_model.load_state_dict(torch.load(pytorch_path, map_location="cpu"))
            loaded_model.eval()
            self.model = loaded_model.to(self.device)
            self.backend = "pytorch"
            print("Loaded PyTorch model from", pytorch_path)

        if self.onnx_session is None and self.model is None:
            raise FileNotFoundError("No valid model found (.onnx, .pt, or .pth).")

        metadata_path = project_root / "data" / "processed" / "metadata.json"
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        self.class_mapping = {int(k): v for k, v in metadata["class_mapping"].items()}
        self.feature_cols = metadata["feature_cols"]

    def _preprocess(self, sensor_window, require_full_window=False):
        if isinstance(sensor_window, list):
            if require_full_window and len(sensor_window) != WINDOW_SIZE:
                raise ValueError(
                    f"Expected exactly {WINDOW_SIZE} time steps, received {len(sensor_window)}"
                )
            if require_full_window:
                for step_index, step in enumerate(sensor_window):
                    missing = [col for col in self.feature_cols if col not in step]
                    if missing:
                        raise ValueError(
                            f"Window step {step_index} is missing features: {', '.join(missing)}"
                        )
            sequence = [
                [step.get(col, 0.0) for col in self.feature_cols]
                for step in sensor_window
            ]
        else:
            sequence = [[sensor_window.get(col, 0.0) for col in self.feature_cols]]

        seq_array = np.array(sequence, dtype=np.float32)
        if not np.isfinite(seq_array).all():
            raise ValueError("Sensor input contains NaN or infinite values")

        if self.scaler_mean is not None:
            seq_array = (seq_array - self.scaler_mean) / self.scaler_std

        target_len = WINDOW_SIZE
        if len(seq_array) < target_len:
            pad = np.zeros(
                (target_len - len(seq_array), len(self.feature_cols)),
                dtype=np.float32,
            )
            seq_array = np.vstack([seq_array, pad])
        else:
            seq_array = seq_array[:target_len]

        return np.transpose(seq_array, (1, 0))[None, ...]

    def _predict_proba(self, input_tensor):
        if self.onnx_session is not None:
            ort_input = input_tensor.astype(np.float32)
            logits = self.onnx_session.run(["output"], {"input": ort_input})[0][0]
            exp_logits = np.exp(logits - np.max(logits))
            return exp_logits / np.sum(exp_logits)

        import torch

        with torch.no_grad():
            logits = self.model(torch.from_numpy(input_tensor))
            return torch.softmax(logits, dim=1)[0].cpu().numpy()

    @staticmethod
    def _event_id(sensor_data):
        payload = json.dumps(sensor_data, sort_keys=True, separators=(",", ":"), default=str)
        return "evt_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    def predict(self, sensor_data, require_full_window=False):
        input_tensor = self._preprocess(
            sensor_data,
            require_full_window=require_full_window,
        )
        probs = self._predict_proba(input_tensor)
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        severity = get_severity_from_prediction(predicted_class, confidence)
        snapshot_source = sensor_data[-1] if isinstance(sensor_data, list) else sensor_data

        sensor_snapshot = {
            key: snapshot_source.get(key) for key in self.feature_cols
        }
        result = {
            "event_id": snapshot_source.get("event_id") or self._event_id(sensor_data),
            "timestamp": snapshot_source.get("timestamp", ""),
            "system_id": snapshot_source.get("system_id", "unknown"),
            "system_type": snapshot_source.get("system_type", "PV"),
            "fault_class": self.class_mapping.get(predicted_class, "Unknown"),
            "severity": severity,
            "confidence": confidence,
            "sensor_snapshot": sensor_snapshot,
            "sensor_units": {key: SENSOR_UNITS[key] for key in self.feature_cols},
            "feature_order": list(self.feature_cols),
            "window_size": len(sensor_data) if isinstance(sensor_data, list) else 1,
            "model_backend": self.backend,
        }
        if isinstance(sensor_data, list):
            result["sensor_window"] = [
                {
                    key: step.get(key)
                    for key in ["timestamp", *self.feature_cols]
                }
                for step in sensor_data
            ]
        return result

    def predict_window(self, sensor_window):
        """Predict from an explicit, complete 50-step window without padding."""
        return self.predict(sensor_window, require_full_window=True)


_inference_engine = None


def get_inference_engine():
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = EdgeInferenceEngine()
    return _inference_engine
