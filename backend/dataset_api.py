
from datetime import datetime, timezone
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
from backend.database import get_db
from backend.models.incident import Incident
from backend.models.investigation import Investigation
from backend.models.response_action import ResponseAction
from response.engine import evaluate_incident

try:
    from detection.autoencoder_detector import AutoencoderDetector
except ImportError:
    AutoencoderDetector = None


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

# Reuse the fitted classifier across API requests in this process.
_DECISION_TREE_DETECTOR = None

def get_decision_tree_detector():
    global _DECISION_TREE_DETECTOR
    if _DECISION_TREE_DETECTOR is None:
        _DECISION_TREE_DETECTOR = NIDSDetector()
    return _DECISION_TREE_DETECTOR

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
    Normalize raw CIC-IDS2017 headers and select training-time features
    in exactly the original order. The target Label is never a model input.
    """
    df = df.copy()
    df.columns = [str(col).replace("\ufeff", "").strip() for col in df.columns]
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after header normalization: {duplicates}")

    lookup = {str(col).strip().lower(): col for col in df.columns}
    selected = {}
    missing = []
    for feature in required_features:
        source = lookup.get(str(feature).strip().lower())
        if source is None:
            missing.append(str(feature).strip())
        else:
            selected[feature] = pd.to_numeric(df[source], errors="coerce")

    if missing:
        raise ValueError(
            "This CSV is not compatible with the trained CIC-IDS2017 model. "
            f"Missing {len(missing)} required features: {missing[:20]}"
        )

    model_df = pd.DataFrame(selected, index=df.index)
    model_df = model_df.replace([np.inf, -np.inf], np.nan)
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
    """List datasets newest first so the dashboard can restore the latest alert context."""
    dataset_entries = []
    for folder in UPLOAD_DIR.iterdir():
        if folder.is_dir() and (folder / "metadata.json").exists():
            metadata = get_metadata(folder)
            metadata["uploaded_at"] = datetime.fromtimestamp(
                folder.stat().st_mtime, tz=timezone.utc
            ).isoformat()
            dataset_entries.append(metadata)

    dataset_entries.sort(key=lambda item: item.get("uploaded_at", ""), reverse=True)
    return make_json_safe({
        "total": len(dataset_entries),
        "datasets": dataset_entries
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

        decision_tree = get_decision_tree_detector()
        print("MODEL SUPPORTED ATTACK CLASSES:", decision_tree.model.classes_)

        decision_tree_results = decision_tree.detect(
            model_df
        )

        if len(decision_tree_results) != len(df):

            raise RuntimeError(
                "Decision Tree prediction count mismatch"
            )

        # ------------------------------------------
        # STEP 4: OPTIONAL AUTOENCODER ANOMALY DETECTION
        # ------------------------------------------
        if AutoencoderDetector is not None:
            autoencoder = AutoencoderDetector()
            autoencoder_results = autoencoder.detect(model_df)
            if len(autoencoder_results) != len(df):
                raise RuntimeError("Autoencoder prediction count mismatch")
            autoencoder_available = True
        else:
            autoencoder_results = [
                {"anomaly_score": None, "is_anomaly": False, "anomaly_status": "Unavailable"}
                for _ in range(len(df))
            ]
            autoencoder_available = False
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

        if autoencoder_available and "is_anomaly" in result_df.columns:
            anomaly_count = int(result_df["is_anomaly"].astype(bool).sum())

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
                "anomaly_detection": "Autoencoder" if autoencoder_available else "Unavailable"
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
# 7. GROUPED MITRE / RAG / OLLAMA INVESTIGATIONS
# --------------------------------------------------

@router.post("/{dataset_id}/investigations")
def investigate_detected_attacks(dataset_id: str, db=Depends(get_db)):
    """Generate grouped reports and persist them for the Security Alerts workspace."""
    folder = get_dataset_folder(dataset_id)
    metadata = get_metadata(folder)
    prediction_path = folder / "predictions.csv"
    if not prediction_path.exists():
        raise HTTPException(status_code=409, detail="Run prediction before investigation.")

    rows = pd.read_csv(prediction_path)
    required_columns = {"status", "attack_type"}
    if rows.empty or not required_columns.issubset(rows.columns):
        return {"dataset_id": dataset_id, "attack_type_count": 0, "total_attack_flows": 0,
                "investigations": [], "message": "No prediction rows are available."}

    attacks = rows[
        (rows["status"].astype(str).str.lower() == "attack")
        & rows["attack_type"].notna()
    ]
    if attacks.empty:
        return {"dataset_id": dataset_id, "attack_type_count": 0,
                "total_attack_flows": 0, "investigations": [],
                "message": "No attack classes were detected; BENIGN rows do not generate alerts."}

    member2_root = ROOT / "member2"
    if str(member2_root) not in sys.path:
        sys.path.insert(0, str(member2_root))
    try:
        from investigation.alert_schema import SecurityAlert
        from investigation.investigator import investigate_alert
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Investigation stack could not load. Install member2/requirements.txt, "
                "including faiss-cpu and sentence-transformers. "
                f"Import error: {type(exc).__name__}: {exc}"
            ),
        )

    def safe_text(value):
        return str(value) if value is not None and pd.notna(value) else None

    def safe_int(value):
        try:
            return int(value) if value is not None and pd.notna(value) else None
        except (TypeError, ValueError, OverflowError):
            return None

    def safe_float(value, default=0.0):
        try:
            result = float(value)
            return result if np.isfinite(result) else default
        except (TypeError, ValueError, OverflowError):
            return default

    reports = []
    dataset_name = metadata.get("filename", "uploaded CSV")
    for attack_type, group in attacks.groupby("attack_type", sort=True):
        confidences = pd.to_numeric(group.get("confidence"), errors="coerce").dropna()
        average_confidence = float(confidences.mean()) if not confidences.empty else 0.0
        first = group.iloc[0]

        alert = SecurityAlert(
            alert_id=f"DATASET-{dataset_id[:8]}-{uuid.uuid4().hex[:8].upper()}",
            timestamp=pd.Timestamp.utcnow().isoformat(),
            source_ip=safe_text(first.get("source_ip")),
            destination_ip=safe_text(first.get("destination_ip")),
            source_port=safe_int(first.get("Source Port")),
            destination_port=safe_int(first.get("Destination Port")),
            protocol=safe_text(first.get("Protocol")),
            attack_type=str(attack_type),
            label=str(attack_type),
            confidence=max(0.0, min(1.0, average_confidence)),
            average_confidence=max(0.0, min(1.0, average_confidence)),
            occurrence_count=int(len(group)),
            dataset=dataset_name,
        )

        try:
            report = investigate_alert(alert)
        except Exception as exc:
            report = {
                "investigation_id": f"INV-{alert.alert_id}",
                "alert_id": alert.alert_id,
                "attack_type": str(attack_type),
                "occurrence_count": int(len(group)),
                "average_confidence": average_confidence,
                "severity": "undetermined",
                "summary": "Detection succeeded, but this investigation failed.",
                "observed_facts": [f"{attack_type} predicted in {len(group)} flow record(s)."],
                "mitre_technique": {},
                "evidence": [],
                "recommendations": ["Review the matching flows and associated logs.",
                                    "Check RAG/Ollama service status and retry."],
                "uncertainties": [f"{type(exc).__name__}: {exc}"],
                "rag_status": "failed",
                "llm_status": "failed",
            }

        report["attack_type"] = str(attack_type)
        report["occurrence_count"] = int(len(group))
        report["average_confidence"] = average_confidence
        report["sample_rows"] = make_json_safe(
            group.head(5).drop(
                columns=["status", "prediction", "attack_type", "confidence"],
                errors="ignore",
            ).to_dict(orient="records")
        )

        severity_text = str(report.get("severity") or "medium").upper()
        if severity_text not in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}:
            severity_text = "MEDIUM"

        source_ip = safe_text(first.get("source_ip"))
        destination_ip = safe_text(first.get("destination_ip"))
        confidence_value = max(0.0, min(1.0, safe_float(average_confidence)))

        description = (
            f"{attack_type}: {len(group)} flow record(s) detected in "
            f"{dataset_name}. {report.get('summary', '')}"
        )[:4000]

        # Idempotency: one dataset incident per detected attack class.
        dataset_marker = f"[dataset:{dataset_id}]"
        incident = db.query(Incident).filter(
            Incident.description.like(f"{dataset_marker}%")
        ).filter(Incident.attack_type == str(attack_type)).first()

        if incident is None:
            incident = Incident(
                source_ip=source_ip,
                destination_ip=destination_ip,
                attack_type=str(attack_type)[:100],
                severity=severity_text,
                confidence=confidence_value,
                description=f"[dataset:{dataset_id}] {description}",
                status="OPEN",
            )
            db.add(incident)
            db.flush()
        else:
            incident.source_ip = source_ip
            incident.destination_ip = destination_ip
            incident.severity = severity_text
            incident.confidence = confidence_value
            incident.description = f"[dataset:{dataset_id}] {description}"

        # Create one pending response recommendation per incident.
        # Reprocessing the same dataset updates the incident without duplicating actions.
        existing_action = db.query(ResponseAction).filter(
            ResponseAction.incident_id == incident.id
        ).first()
        if existing_action is None:
            recommendation = evaluate_incident(incident)
            db.add(ResponseAction(
                incident_id=incident.id,
                recommended_action=recommendation["recommended_action"],
                priority=recommendation["priority"],
                approval_status="PENDING",
                execution_status="NOT_EXECUTED",
                notes="Awaiting administrator review.",
            ))

        # Each dataset/attack incident must own its own investigation record.
        # The unique incident_id constraint prevents accidental cross-linking.
        investigation = db.query(Investigation).filter(
            Investigation.incident_id == incident.id
        ).first()

        report["dataset_id"] = dataset_id
        report["dataset_filename"] = dataset_name
        report["attack_type"] = str(attack_type)
        report["occurrence_count"] = int(len(group))
        report["average_confidence"] = average_confidence

        if investigation is None:
            investigation = Investigation(
                incident_id=incident.id,
                report_data=make_json_safe(report),
                processing_status="COMPLETED",
                workflow_status="NEW",
            )
            db.add(investigation)
        else:
            investigation.report_data = make_json_safe(report)
            investigation.processing_status = "COMPLETED"
            investigation.workflow_status = investigation.workflow_status or "NEW"

        db.flush()
        report["database_incident_id"] = incident.id
        report["database_investigation_id"] = investigation.id
        reports.append(make_json_safe(report))

    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Could not save dataset alerts and investigations: {type(exc).__name__}: {exc}",
        )

    return make_json_safe({
        "dataset_id": dataset_id,
        "filename": dataset_name,
        "attack_type_count": len(reports),
        "total_attack_flows": int(len(attacks)),
        "investigations": reports,
        "message": f"Saved {len(reports)} grouped attack alert(s) and linked investigation report(s).",
    })

@router.get("/{dataset_id}/alerts")
def get_dataset_alerts(dataset_id: str, db=Depends(get_db)):
    """Return only the incidents and linked investigations for this dataset."""
    folder = get_dataset_folder(dataset_id)
    marker = f"[dataset:{dataset_id}]"
    incidents = (
        db.query(Incident)
        .filter(Incident.description.like(f"{marker}%"))
        .order_by(Incident.id.desc())
        .all()
    )
    results = []
    for incident in incidents:
        investigation = (
            db.query(Investigation)
            .filter(Investigation.incident_id == incident.id)
            .first()
        )
        report = investigation.report_data if investigation and isinstance(
            investigation.report_data, dict
        ) else {}
        results.append({
            "id": incident.id,
            "alert_id": incident.id,
            "incident_id": incident.id,
            "source_ip": incident.source_ip,
            "destination_ip": incident.destination_ip,
            "attack_type": incident.attack_type,
            "severity": incident.severity,
            "confidence": incident.confidence,
            "detection_confidence": report.get(
                "detection_confidence", incident.confidence
            ),
            "description": incident.description.removeprefix(f"{marker} ").strip(),
            "status": incident.status,
            "created_at": incident.created_at,
            "dataset_id": dataset_id,
            "dataset": report.get("dataset", get_metadata(folder).get("filename")),
            "occurrence_count": report.get("occurrence_count"),
            "average_confidence": report.get("average_confidence"),
            "investigation_id": investigation.id if investigation else None,
            "processing_status": investigation.processing_status if investigation else "NOT_STARTED",
            "workflow_status": investigation.workflow_status if investigation else "NEW",
            "report_data": report,
        })
    return make_json_safe({
        "dataset_id": dataset_id,
        "alert_count": len(results),
        "alerts": results,
    })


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
