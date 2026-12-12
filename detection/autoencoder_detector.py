import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "autoencoder"
MODEL_PATH = MODEL_DIR / "autoencoder_best.pt"
CONFIG_PATH = MODEL_DIR / "autoencoder_config.json"
FEATURE_PATH = ROOT / "models" / "preprocessing" / "feature_columns.json"
SCALER_PATH = ROOT / "models" / "preprocessing" / "standard_scaler.joblib"
MEDIANS_PATH = ROOT / "models" / "preprocessing" / "imputation_medians.json"
DEVICE = torch.device("cpu")

def extract_ip_metadata(data):
    """Read IP metadata from the original CSV, not from model features."""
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

class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

class AutoencoderDetector:
    def __init__(self):
        for path, message in [
            (MODEL_PATH, "Autoencoder model not found"),
            (CONFIG_PATH, "Autoencoder configuration not found"),
            (FEATURE_PATH, "Feature configuration not found"),
            (SCALER_PATH, "Standard scaler not found"),
            (MEDIANS_PATH, "Imputation medians not found")
        ]:
            if not path.exists():
                raise FileNotFoundError(f"{message}: {path}")

        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        with open(FEATURE_PATH, "r", encoding="utf-8") as f:
            self.features = json.load(f)

        if self.config.get("feature_columns") != self.features:
            raise ValueError(
                "Autoencoder feature columns do not match "
                "the preprocessing feature configuration."
            )

        self.input_dim = int(self.config.get("input_features", len(self.features)))
        if self.input_dim != len(self.features):
            raise ValueError("Autoencoder input dimension does not match the feature count.")

        self.scaler = joblib.load(SCALER_PATH)
        with open(MEDIANS_PATH, "r", encoding="utf-8") as f:
            raw_medians = json.load(f)
        self.medians = {str(k).strip(): float(v) for k, v in raw_medians.items()}
        if self.scaler.n_features_in_ != self.input_dim:
            raise ValueError("Scaler feature count does not match Autoencoder input dimension.")
        self.threshold = float(self.config["threshold"])
        self.model = Autoencoder(input_dim=self.input_dim).to(DEVICE)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def preprocess(self, data):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        # Match CSV columns even if their headers contain extra spaces.
        normalized_columns = {
            str(column).strip(): column for column in data.columns
        }
        missing = [
            feature for feature in self.features
            if feature.strip() not in normalized_columns
        ]
        if missing:
            raise ValueError(f"Missing Autoencoder features: {missing}")

        X = pd.DataFrame(index=data.index)
        for feature in self.features:
            original_column = normalized_columns[feature.strip()]
            X[feature] = pd.to_numeric(data[original_column], errors="coerce")

        # Apply the same cleaning rules used by the training preprocessing.
        X = X.replace([np.inf, -np.inf], np.nan)

        nonnegative_features = {
            "Flow Duration",
            "Flow Packets/s",
            "Flow Bytes/s",
            "min_seg_size_forward",
            "Bwd Header Length"
        }
        for feature in self.features:
            if feature.strip() in nonnegative_features:
                X.loc[X[feature] < 0, feature] = np.nan

        missing_medians = [
            feature for feature in self.features
            if feature.strip() not in self.medians
        ]
        if missing_medians:
            raise ValueError(f"Missing imputation medians: {missing_medians}")

        fill_values = {
            feature: self.medians[feature.strip()]
            for feature in self.features
        }
        X = X.fillna(fill_values)

        # Apply the scaler fitted during preprocessing and used for training.
        scaled = self.scaler.transform(X[self.features].to_numpy(dtype=np.float64))

        return np.nan_to_num(
            scaled.astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0
        )

    def detect(self, data):
        # Preserve original IP metadata while using only the 70 numeric features
        # for reconstruction-error calculation.
        ip_metadata = extract_ip_metadata(data)
        X = self.preprocess(data)
        tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        results = []
        batch_size = 1024

        with torch.no_grad():
            for start in range(0, len(tensor), batch_size):
                batch = tensor[start:start + batch_size]
                reconstructed = self.model(batch)
                errors = torch.mean((batch - reconstructed) ** 2, dim=1)
                scores = errors.cpu().numpy()

                for offset, score in enumerate(scores):
                    index = start + offset
                    is_anomaly = bool(score > self.threshold)
                    result = {
                        "anomaly_score": float(score),
                        "is_anomaly": is_anomaly,
                        "anomaly_status": "Anomaly" if is_anomaly else "Normal"
                    }
                    for key, values in ip_metadata.items():
                        result[key] = values[index]
                    results.append(result)
        return results
