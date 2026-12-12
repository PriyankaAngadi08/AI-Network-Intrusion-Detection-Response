
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

TRAIN_FILE = ROOT / "datasets/processed/training_processed.csv"
VAL_FILE = ROOT / "datasets/processed/validation_processed.csv"
TEST_FILE = ROOT / "datasets/processed/test_processed.csv"

FEATURE_FILE = ROOT / "models/preprocessing/feature_columns.json"

OUTPUT_DIR = ROOT / "models/autoencoder"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50000
TRAIN_SAMPLES_PER_CHUNK = 1500
VAL_SAMPLES_PER_CHUNK = 2000

BATCH_SIZE = 1024
EPOCHS = 8
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

# --------------------------------------------------
# LOAD FEATURE CONFIGURATION
# --------------------------------------------------

with open(FEATURE_FILE, "r") as f:
    FEATURES = json.load(f)

INPUT_DIM = len(FEATURES)

print("Features:", INPUT_DIM)
print("Device:", DEVICE)


# --------------------------------------------------
# HELPER: FIND LABEL COLUMN
# --------------------------------------------------

def find_label_column(columns):

    return next(
        (
            col for col in columns
            if col.strip().lstrip("\ufeff") == "Label"
        ),
        None
    )


# --------------------------------------------------
# COLLECT BENIGN SAMPLES IN CHUNKS
# --------------------------------------------------

def collect_benign_samples(file_path, samples_per_chunk):

    samples = []

    reader = pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE
    )

    for chunk_number, chunk in enumerate(reader):

        label_column = find_label_column(chunk.columns)

        if label_column is None:
            raise ValueError(
                f"Label column missing in {file_path}. "
                f"Available columns: {list(chunk.columns)}"
            )

        # Select BENIGN records only
        benign = chunk[
            chunk[label_column]
            .astype(str)
            .str.strip()
            .str.upper() == "BENIGN"
        ]

        if benign.empty:
            continue

        # Randomly sample BENIGN records
        selected = benign.sample(
            n=min(samples_per_chunk, len(benign)),
            random_state=42 + chunk_number
        )

        # Extract the 70 original feature columns
        X = selected[FEATURES].apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.to_numpy(dtype=np.float32)

        X = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        samples.append(X)

        total_samples = sum(len(x) for x in samples)

        print(
            f"Processed chunk {chunk_number + 1} | "
            f"Benign samples collected: {total_samples}"
        )

    if not samples:
        raise ValueError(
            f"No BENIGN records found in {file_path}"
        )

    return np.concatenate(samples, axis=0)


# --------------------------------------------------
# AUTOENCODER ARCHITECTURE
# --------------------------------------------------

class Autoencoder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 8)
        )

        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),

            nn.Linear(16, 32),
            nn.ReLU(),

            nn.Linear(32, input_dim)
        )

    def forward(self, x):

        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        return reconstructed


# --------------------------------------------------
# LOAD TRAINING AND VALIDATION DATA
# --------------------------------------------------

print("\nLoading BENIGN training samples...")

X_train = collect_benign_samples(
    TRAIN_FILE,
    TRAIN_SAMPLES_PER_CHUNK
)

print("\nTraining samples:", X_train.shape)

print("\nLoading BENIGN validation samples...")

X_val = collect_benign_samples(
    VAL_FILE,
    VAL_SAMPLES_PER_CHUNK
)

print("\nValidation samples:", X_val.shape)

train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

model = Autoencoder(INPUT_DIM).to(DEVICE)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

best_model_path = OUTPUT_DIR / "autoencoder_best.pt"


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

print("\nStarting Autoencoder training...\n")

start_time = time.time()

for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for (batch,) in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = criterion(
            reconstructed,
            batch
        )

        loss.backward()

        optimizer.step()

        train_loss += loss.item() * len(batch)

    train_loss /= len(train_tensor)

    # Validation
    model.eval()

    with torch.no_grad():

        reconstructed = model(val_tensor)

        val_loss = criterion(
            reconstructed,
            val_tensor
        ).item()

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} | "
        f"Validation Loss: {val_loss:.6f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            best_model_path
        )

print(
    "\nTraining completed in "
    f"{time.time() - start_time:.2f} seconds"
)


# --------------------------------------------------
# LOAD BEST MODEL
# --------------------------------------------------

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=DEVICE
    )
)

model.eval()


# --------------------------------------------------
# CALCULATE ANOMALY THRESHOLD
# --------------------------------------------------

print("\nCalculating anomaly threshold...")

validation_errors = []

with torch.no_grad():

    for start in range(
        0,
        len(val_tensor),
        BATCH_SIZE
    ):

        batch = val_tensor[
            start:start + BATCH_SIZE
        ]

        reconstructed = model(batch)

        errors = torch.mean(
            (batch - reconstructed) ** 2,
            dim=1
        )

        validation_errors.extend(
            errors.numpy().tolist()
        )

# 99th percentile threshold
THRESHOLD = float(
    np.percentile(validation_errors, 99)
)

print("Anomaly threshold:", THRESHOLD)


# --------------------------------------------------
# SAVE THRESHOLD AND CONFIGURATION
# --------------------------------------------------

config = {
    "input_features": INPUT_DIM,
    "feature_columns": FEATURES,
    "threshold": THRESHOLD,
    "threshold_percentile": 99,
    "training_samples": len(X_train),
    "validation_samples": len(X_val),
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "latent_dimension": 8,
    "training_type": "BENIGN only",
    "reconstruction_loss": "Mean Squared Error",
}

with open(
    OUTPUT_DIR / "autoencoder_config.json",
    "w"
) as f:

    json.dump(config, f, indent=4)


# --------------------------------------------------
# TEST ON COMPLETE TEST DATASET
# --------------------------------------------------

print("\nEvaluating on test dataset...")

y_true_all = []
y_pred_all = []
errors_all = []

reader = pd.read_csv(
    TEST_FILE,
    chunksize=CHUNK_SIZE
)

with torch.no_grad():

    for chunk_number, chunk in enumerate(reader):

        # Find Label column safely
        label_column = find_label_column(chunk.columns)

        if label_column is None:
            raise ValueError(
                f"Label column missing in test dataset. "
                f"Available columns: {list(chunk.columns)}"
            )

        # Actual labels:
        # BENIGN = 0
        # Any attack = 1
        labels = (
            chunk[label_column]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        y_true = (
            labels != "BENIGN"
        ).astype(int).to_numpy()

        # Extract 70 input features
        X = chunk[FEATURES].apply(
            pd.to_numeric,
            errors="coerce"
        ).to_numpy(dtype=np.float32)

        X = np.nan_to_num(
            X,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        batch_tensor = torch.tensor(
            X,
            dtype=torch.float32
        )

        chunk_errors = []

        # Calculate reconstruction error in batches
        for start in range(
            0,
            len(batch_tensor),
            BATCH_SIZE
        ):

            batch = batch_tensor[
                start:start + BATCH_SIZE
            ]

            reconstructed = model(batch)

            errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1
            )

            chunk_errors.extend(
                errors.numpy().tolist()
            )

        chunk_errors = np.array(chunk_errors)

        # Predict anomaly based on threshold
        predictions = (
            chunk_errors > THRESHOLD
        ).astype(int)

        y_true_all.extend(
            y_true.tolist()
        )

        y_pred_all.extend(
            predictions.tolist()
        )

        errors_all.extend(
            chunk_errors.tolist()
        )

        print(
            f"Test chunk {chunk_number + 1} processed | "
            f"Records: {len(y_true_all)}"
        )


# --------------------------------------------------
# EVALUATION RESULTS
# --------------------------------------------------

y_true_all = np.array(y_true_all)
y_pred_all = np.array(y_pred_all)

accuracy = accuracy_score(
    y_true_all,
    y_pred_all
)

precision = precision_score(
    y_true_all,
    y_pred_all,
    zero_division=0
)

recall = recall_score(
    y_true_all,
    y_pred_all,
    zero_division=0
)

f1 = f1_score(
    y_true_all,
    y_pred_all,
    zero_division=0
)

cm = confusion_matrix(
    y_true_all,
    y_pred_all,
    labels=[0, 1]
)

print("\n========== AUTOENCODER RESULTS ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_true_all,
        y_pred_all,
        labels=[0, 1],
        target_names=["BENIGN", "ANOMALY"],
        zero_division=0
    )
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "threshold": THRESHOLD,
    "test_records": len(y_true_all),
    "confusion_matrix": cm.tolist(),
    "anomalies_detected": int(np.sum(y_pred_all)),
    "actual_attack_records": int(np.sum(y_true_all)),
}

with open(
    OUTPUT_DIR / "autoencoder_results.json",
    "w"
) as f:

    json.dump(results, f, indent=4)


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nModel saved:", best_model_path)
print("Configuration saved:", OUTPUT_DIR / "autoencoder_config.json")
print("Results saved:", OUTPUT_DIR / "autoencoder_results.json")

print("\nAUTOENCODER IMPLEMENTATION COMPLETED")
