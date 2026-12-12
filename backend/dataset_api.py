
from importlib import metadata
from importlib.metadata import metadata
import json
from pyexpat import features
from pyexpat import features
import uuid
import shutil
import sys
from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    UploadFile
)
from fastapi.responses import FileResponse


# --------------------------------------------------
# PROJECT ROOT AND IMPORTS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.auth import get_current_admin
from detection.nids_detector import NIDSDetector
from detection.autoencoder_detector import AutoencoderDetector


# --------------------------------------------------
# ROUTER CONFIGURATION
# --------------------------------------------------

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Dataset Management"],
    dependencies=[Depends(get_current_admin)]
)

UPLOAD_DIR = ROOT / "data" / "uploads"

FEATURE_FILE = (
    ROOT / "models" / "preprocessing" / "feature_columns.json"
)

MAX_FILE_SIZE = 25 * 1024 * 1024

MAX_PREDICTION_ROWS = 100000

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. JSON SAFE CONVERSION
# --------------------------------------------------

def make_json_safe(value):
    """Convert NaN, infinity and NumPy values into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float) and not np.isfinite(value):
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


# --------------------------------------------------
# 2. HELPER FUNCTIONS
# --------------------------------------------------

def get_required_features():
    """Load exact feature names used during model training."""

    if not FEATURE_FILE.exists():
        raise HTTPException(
            status_code=500,
            detail="Model feature file not found"
        )

    with open(FEATURE_FILE, "r", encoding="utf-8") as f:
        features = json.load(f)

    if not isinstance(features, list) or not features:
        raise HTTPException(
            status_code=500,
            detail="Invalid model feature configuration"
        )

    return features


def get_dataset_folder(dataset_id):

    try:
        dataset_id = str(uuid.UUID(dataset_id))

    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID"
        )

    folder = UPLOAD_DIR / dataset_id

    if not folder.is_dir():
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    return folder


def get_metadata(folder):

    path = folder / "metadata.json"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Metadata not found"
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_preview(df):

    preview = df.head(10).astype(object)

    preview = preview.where(
        pd.notna(preview),
        None
    )

    return make_json_safe(
        preview.to_dict(orient="records")
    )


def normalize_columns(df):
    """Normalize CSV headers without changing saved model feature names."""
    df = df.copy()
    df.columns = [
        str(col).replace("\ufeff", "").strip()
        for col in df.columns
    ]

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after normalization: {duplicates}")

    return df


def prepare_model_features(df, required_features):
    """
    Select the exact 70 features in the saved training order.
    Label and other metadata columns are excluded.
    """
    df = normalize_columns(df)

    available = set(df.columns)
    missing = [
        feature for feature in required_features
        if feature.strip() not in available
    ]

    if missing:
        raise ValueError(f"Missing model features: {missing}")

    model_df = pd.DataFrame(index=df.index)

    for feature in required_features:
        source_column = feature.strip()

        model_df[feature] = pd.to_numeric(
            df[source_column],
            errors="coerce"
        )

    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    return df, model_df




# --------------------------------------------------
# 3. UPLOAD CSV DATASET
# --------------------------------------------------
def prepare_model_features(df, required_features):
    df = df.copy()

    # Normalize CSV column names
    df.columns = [
        str(col).replace("\ufeff", "").strip()
        for col in df.columns
    ]

    if df.columns.duplicated().any():
        raise ValueError("Duplicate columns found after header normalization.")

    available = set(df.columns)

    missing = [
        feature for feature in required_features
        if feature.strip() not in available
    ]

    if missing:
        raise ValueError(
            f"Missing required CIC-IDS2017 features: {missing}"
        )

    # Preserve the exact feature names and order expected by the models
    model_df = pd.DataFrame(index=df.index)

    for feature in required_features:
        model_df[feature] = pd.to_numeric(
            df[feature.strip()],
            errors="coerce"
        )

    return df, model_df

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are allowed"
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty file"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 25 MB"
        )

    dataset_id = str(uuid.uuid4())

    folder = UPLOAD_DIR / dataset_id

    try:

        df = pd.read_csv(BytesIO(content))

        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no data"
            )

        required = get_required_features()

        df, model_df = prepare_model_features(
            df,
            required
        )

        missing = []

        folder.mkdir(parents=True)

        df.to_csv(
            folder / "dataset.csv",
            index=False
        )

        metadata = {
            "dataset_id": dataset_id,
            "filename": Path(file.filename).name,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(df.columns),
            "missing_values": int(
                df.isnull().sum().sum()
            ),
            "duplicate_rows": int(
                df.duplicated().sum()
            ),
            "required_features": len(required),
            "available_features": len(required) - len(missing),
            "missing_features": missing,
            "prediction_ready": len(missing) == 0
        }

        with open(
            folder / "metadata.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metadata,
                f,
                indent=4
            )

        # Automatically run both models after upload
        prediction = predict_dataset(dataset_id)

        return make_json_safe({
            "message": "Dataset uploaded and analyzed successfully",
            "dataset": metadata,
            "preview": make_preview(df),
            "prediction": prediction
        })

    except HTTPException:

        if folder.exists():
            shutil.rmtree(folder)

        raise

    except Exception as error:

        if folder.exists():
            shutil.rmtree(folder)

        raise HTTPException(
            status_code=400,
            detail=f"Upload failed: {str(error)}"
        )

    finally:
        await file.close()


# --------------------------------------------------
# 4. LIST ALL DATASETS
# --------------------------------------------------

@router.get("/")
def list_datasets():

    datasets = []

    for folder in UPLOAD_DIR.iterdir():

        if folder.is_dir() and (folder / "metadata.json").exists():

            datasets.append(
                get_metadata(folder)
            )

    return make_json_safe({
        "total": len(datasets),
        "datasets": datasets
    })


# --------------------------------------------------
# 5. GET DATASET DETAILS
# --------------------------------------------------

@router.get("/{dataset_id}")
def get_dataset(dataset_id: str):

    folder = get_dataset_folder(dataset_id)

    metadata = get_metadata(folder)

    dataset_path = folder / "dataset.csv"

    if not dataset_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Dataset CSV not found"
        )

    df = pd.read_csv(dataset_path)

    return make_json_safe({
        "dataset": metadata,
        "preview": make_preview(df)
    })


# --------------------------------------------------
# 6. DECISION TREE + AUTOENCODER PREDICTION
# --------------------------------------------------

@router.post("/{dataset_id}/predict")
def predict_dataset(dataset_id: str):

    folder = get_dataset_folder(dataset_id)

    metadata = get_metadata(folder)

    # Check whether the uploaded dataset has all features
    if not metadata.get("prediction_ready"):

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Missing required model features",
                "missing_features": metadata.get(
                    "missing_features",
                    []
                )
            }
        )

    try:

        # ------------------------------------------
        # STEP 1: LOAD DATASET
        # ------------------------------------------

        dataset_path = folder / "dataset.csv"

        if not dataset_path.exists():

            raise HTTPException(
                status_code=404,
                detail="Dataset CSV not found"
            )

        df = pd.read_csv(dataset_path)

        if df.empty:

            raise HTTPException(
                status_code=400,
                detail="Dataset contains no records"
            )

        if len(df) > MAX_PREDICTION_ROWS:

            raise HTTPException(
                status_code=413,
                detail=(
                    f"Maximum {MAX_PREDICTION_ROWS} "
                    "rows per prediction"
                )
            )

        # ------------------------------------------
        # STEP 2: SELECT EXACT 70 MODEL FEATURES
        # ------------------------------------------

        features = get_required_features()

        df, model_df = prepare_model_features(
            df,
            features
        )

        # ------------------------------------------
        # STEP 3: DECISION TREE CLASSIFICATION
        # ------------------------------------------

        decision_tree = NIDSDetector()
        print("MODEL SUPPORTED ATTACK CLASSES:", decision_tree.model.classes_)

        decision_tree_results = decision_tree.detect(
            model_df
        )

        if len(decision_tree_results) != len(df):

            raise RuntimeError(
                "Decision Tree prediction count mismatch"
            )

        # ------------------------------------------
        # STEP 4: AUTOENCODER ANOMALY DETECTION
        # ------------------------------------------

        # Autoencoder performs its own preprocessing
        # using the same method as its training script.

        autoencoder = AutoencoderDetector()

        autoencoder_results = autoencoder.detect(
            model_df
        )

        if len(autoencoder_results) != len(df):

            raise RuntimeError(
                "Autoencoder prediction count mismatch"
            )

        # ------------------------------------------
        # STEP 5: COMBINE BOTH MODEL RESULTS
        # ------------------------------------------

        decision_tree_df = pd.DataFrame(
            decision_tree_results
        )

        autoencoder_df = pd.DataFrame(
            autoencoder_results
        )

        result_df = pd.concat(
            [
                decision_tree_df.reset_index(drop=True),
                autoencoder_df.reset_index(drop=True)
            ],
            axis=1
        )

        # ------------------------------------------
        # STEP 6: SAVE COMPLETE PREDICTION RESULTS
        # ------------------------------------------

        # Remove old prediction columns from the uploaded
        # CSV to prevent duplicate column names.
        prediction_columns = [
            "status",
            "prediction",
            "attack_type",
            "confidence",
            "anomaly_score",
            "is_anomaly",
            "anomaly_status"
        ]

        original_data = df.drop(
            columns=[
                col for col in prediction_columns
                if col in df.columns
            ],
            errors="ignore"
        ).copy()

        # Preserve original metadata, including Source IP
        # and Destination IP, and append fresh model results.
        output = pd.concat(
            [
                original_data.reset_index(drop=True),
                result_df.reset_index(drop=True)
            ],
            axis=1
        )

        output_path = folder / "predictions.csv"

        output.to_csv(
        output_path,
        index=False
        )

        # ------------------------------------------
        # STEP 7: GENERATE PREDICTION SUMMARY
        # ------------------------------------------

        attack_count = 0

        benign_count = 0

        anomaly_count = 0

        if "status" in result_df.columns:

            attack_count = int(
                (result_df["status"] == "Attack").sum()
            )

            benign_count = int(
                (result_df["status"] == "Normal").sum()
            )

        if "is_anomaly" in result_df.columns:

            anomaly_count = int(
                result_df["is_anomaly"].astype(bool).sum()
            )

        # ------------------------------------------
        # STEP 8: PREPARE API RESPONSE
        # ------------------------------------------

        # Keep network metadata separate from model input.
        # IP addresses are useful for displaying investigation results,
        # but they are NOT part of the 70 numerical model features.
        response_df = result_df.copy()

        # Match common CIC-IDS2017 header variations, including
        # leading/trailing spaces and underscore/space differences.
        normalized_columns = {
            str(column).strip().lower().replace("_", " "): column
            for column in df.columns
        }

        metadata_aliases = {
            "source_ip": ("source ip", "src ip", "source address"),
            "destination_ip": (
                "destination ip",
                "dest ip",
                "destination address",
                "dst ip"
            )
        }

        for output_name, aliases in metadata_aliases.items():
            original_column = next(
                (
                    normalized_columns[alias]
                    for alias in aliases
                    if alias in normalized_columns
                ),
                None
            )

            if original_column is not None:
                response_df[output_name] = (
                    df[original_column].reset_index(drop=True)
                )

        safe_predictions = make_json_safe(
            response_df.head(20).to_dict(
                orient="records"
            )
        )

        return make_json_safe({

            "message": (
                "Decision Tree and Autoencoder "
                "prediction completed successfully"
            ),

            "dataset_id": dataset_id,

            "total_rows": len(df),

            "predicted_rows": len(result_df),

            "models": {
                "classification": "Decision Tree",
                "anomaly_detection": "Autoencoder"
            },

            "summary": {
                "benign_count": benign_count,
                "attack_count": attack_count,
                "anomaly_count": anomaly_count
            },

            "prediction_columns": list(response_df.columns),

            "predictions": safe_predictions,

            "download_available": True

        })

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# --------------------------------------------------
# 7. DOWNLOAD PREDICTION RESULTS
# --------------------------------------------------

@router.get("/{dataset_id}/predictions.csv")
def download_predictions(dataset_id: str):

    folder = get_dataset_folder(dataset_id)

    output = folder / "predictions.csv"

    if not output.exists():

        raise HTTPException(
            status_code=404,
            detail="Predictions not available. Run prediction first."
        )

    return FileResponse(
        path=output,
        media_type="text/csv",
        filename="predictions.csv"
    )
