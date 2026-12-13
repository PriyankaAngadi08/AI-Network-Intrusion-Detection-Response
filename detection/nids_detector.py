import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import csv

from detection.preprocessing_utils import preprocess_network_traffic
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "baselines" / "decision_tree.joblib"
PREPROCESSING_DIR = PROJECT_ROOT / "models" / "preprocessing"
FEATURE_PATH = PREPROCESSING_DIR / "feature_columns.json"
MEDIANS_PATH = PREPROCESSING_DIR / "imputation_medians.json"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "detection_log.csv"
ERROR_LOG_FILE = LOG_DIR / "detection_errors.csv"

INVALID_NEGATIVE_FEATURES = [
    " Flow Duration", " Flow Packets/s", "Flow Bytes/s",
    " min_seg_size_forward", " Bwd Header Length"
]

def extract_ip_metadata(data):
    """Read IP metadata from the original CSV without using it as model input."""
    if not isinstance(data, pd.DataFrame):
        return {}
    normalized = {
        str(column).strip().lower().replace("_", " "): column
        for column in data.columns
    }
    aliases = {
        "source_ip": ("source ip", "src ip", "source address"),
        "destination_ip": (
            "destination ip", "dest ip", "destination address", "dst ip"
        )
    }
    metadata = {}
    for output_name, candidates in aliases.items():
        column = next((normalized[name] for name in candidates if name in normalized), None)
        if column is not None:
            metadata[output_name] = data[column].reset_index(drop=True).tolist()
    return metadata

class NIDSDetector:
    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        with open(FEATURE_PATH, "r", encoding="utf-8") as file:
            self.feature_columns = json.load(file)
        with open(MEDIANS_PATH, "r", encoding="utf-8") as file:
            self.medians = json.load(file)

        if self.model.n_features_in_ != len(self.feature_columns):
            raise ValueError("Model and feature count mismatch.")
        if len(self.feature_columns) != len(self.medians):
            raise ValueError("Feature and median count mismatch.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("Model does not support probability prediction.")

        print("NIDS Detector initialized successfully.")
        print("Model: Decision Tree")
        print("Features:", len(self.feature_columns))
        print("Classes:", len(self.model.classes_))
        print("Class names:", self.model.classes_)

    def validate_input(self, data):
        """
        Apply the exact training-time preprocessing pipeline.

        The Decision Tree was trained on StandardScaler-transformed
        features. Feeding raw flow values directly into the tree causes
        incorrect class predictions, even when all 70 columns are present.
        """
        if not isinstance(data, (dict, pd.DataFrame)):
            raise TypeError("Input must be a dictionary or pandas DataFrame.")
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        if data.empty:
            raise ValueError("Input contains no records.")

        missing_features = [
            feature for feature in self.feature_columns
            if feature not in data.columns
        ]
        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features[:20]}"
            )

        # Reuses saved training medians and StandardScaler. Never fit on
        # uploaded/test data.
        scaled = preprocess_network_traffic(data[self.feature_columns].copy())
        if scaled.shape[1] != self.model.n_features_in_:
            raise ValueError("Preprocessed feature count does not match model.")
        if not np.isfinite(scaled.to_numpy(dtype=float)).all():
            raise ValueError("Preprocessing produced invalid model inputs.")
        return scaled

    def detect(self, data):
        try:
            # Preserve original metadata before selecting the model's 70 features.
            ip_metadata = extract_ip_metadata(data)
            features = self.validate_input(data)
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)
            results = []
            log_rows = []

            for index, prediction in enumerate(predictions):
                confidence = float(np.max(probabilities[index]))
                if prediction == "BENIGN":
                    status, attack_type = "Normal", None
                else:
                    status, attack_type = "Attack", str(prediction)

                result = {
                    "status": status,
                    "prediction": str(prediction),
                    "attack_type": attack_type,
                    "confidence": round(confidence, 6)
                }
                for key, values in ip_metadata.items():
                    result[key] = values[index]

                log_rows.append(result)
                results.append(result)

            # One append/open operation per batch instead of one per flow.
            self.log_detections(log_rows)
            return results
        except Exception as error:
            self.log_error(error, type(error).__name__)
            raise

    def log_error(self, error, error_type):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_exists = ERROR_LOG_FILE.exists()
        with open(ERROR_LOG_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file, fieldnames=["timestamp", "error_type", "error_message"]
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "error_type": error_type,
                "error_message": str(error)
            })

    def log_detections(self, results):
        if not results:
            return
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_exists = LOG_FILE.exists()
        fieldnames = [
            "timestamp", "status", "prediction",
            "attack_type", "confidence"
        ]
        timestamp = datetime.now().isoformat(timespec="seconds")
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerows([
                {
                    "timestamp": timestamp,
                    "status": result["status"],
                    "prediction": result["prediction"],
                    "attack_type": result["attack_type"],
                    "confidence": result["confidence"],
                }
                for result in results
            ])

if __name__ == "__main__":
    detector = NIDSDetector()
    print("\nDetector is ready for flow-level traffic records.")
