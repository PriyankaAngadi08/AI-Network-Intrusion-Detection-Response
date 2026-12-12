
import pandas as pd
from pathlib import Path

# Original unprocessed CIC-IDS2017 files
SOURCE_DIR = Path("datasets/MachineLearningCVE")

# Output file
OUTPUT_FILE = Path("datasets/raw_demo_dataset.csv")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

# Maximum records selected per class
TARGETS = {
    "BENIGN": 1000
}
DEFAULT_ATTACK_TARGET = 500

selected = {}
label_column = None
columns = None

csv_files = list(SOURCE_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {SOURCE_DIR}")

for file_path in csv_files:
    print(f"Reading: {file_path.name}")

    for chunk in pd.read_csv(
        file_path,
        chunksize=50000,
        low_memory=False
    ):
        # Normalize column whitespace, not feature values
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            continue

        if columns is None:
            columns = chunk.columns.tolist()
            label_column = "Label"

        # Normalize label text
        chunk[label_column] = chunk[label_column].astype(str).str.strip()

        for label, group in chunk.groupby(label_column):
            target = TARGETS.get(label, DEFAULT_ATTACK_TARGET)
            current = len(selected.get(label, []))
            remaining = target - current

            if remaining <= 0:
                continue

            take = group.sample(
                n=min(remaining, len(group)),
                random_state=42
            )

            selected.setdefault(label, []).append(take)

# Combine selected records
if not selected:
    raise ValueError("No labelled records found. Check the CSV files.")

frames = []

for label, parts in selected.items():
    frames.extend(parts)

result = pd.concat(frames, ignore_index=True)
result = result.sample(frac=1, random_state=42).reset_index(drop=True)

# Save raw data; no scaling or imputation
result.to_csv(OUTPUT_FILE, index=False)

size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)

print("\n=== RAW DEMO DATASET ===")
print("Rows:", len(result))
print("Columns:", len(result.columns))
print("\nRecords per class:")
print(result["Label"].value_counts())
print(f"\nFile size: {size_mb:.2f} MB")
print("Saved to:", OUTPUT_FILE)

if size_mb >= 25:
    print("WARNING: File is 25 MB or larger. Reduce the targets.")
else:
    print("SUCCESS: Dataset is below 25 MB.")
