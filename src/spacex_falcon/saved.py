"""Save experiment tables, and load them only while they still match the data and the code."""

from __future__ import annotations

import json
import os
from dataclasses import fields
from hashlib import sha256
from pathlib import Path

import pandas as pd
import sklearn

from spacex_falcon.data import REQUIRED_COLUMNS
from spacex_falcon.evaluation import ExperimentResults

FILES = {
    "comparison": "model_comparison.csv",
    "folds": "fold_metrics.csv",
    "predictions": "predictions.csv",
    "ablations": "ablation_results.csv",
    "calibration": "calibration_results.csv",
    "calibration_predictions": "calibration_predictions.csv",
    "importance": "permutation_importance.csv",
    "detection": "failure_detection.csv",
    "attempted": "attempted_landings.csv",
}
MANIFEST = "manifest.json"
_EXPERIMENT_CODE = ("evaluation.py", "features.py", "outcomes.py")


def data_fingerprint(data: pd.DataFrame) -> str:
    """Hash the columns that the experiments can read."""
    table = data.sort_values("FlightNumber")[sorted(REQUIRED_COLUMNS)].copy()
    table["Date"] = pd.to_datetime(table["Date"]).dt.strftime("%Y-%m-%d")
    text = table.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    return sha256(text.encode("utf-8")).hexdigest()


def code_fingerprint() -> str:
    """Hash the modules that define the experiments."""
    folder = Path(__file__).resolve().parent
    text = "".join((folder / name).read_text(encoding="utf-8") for name in _EXPERIMENT_CODE)
    return sha256(text.encode("utf-8")).hexdigest()


def reports_folder() -> Path:
    configured = os.getenv("SPACEX_REPORTS_DIR")
    return Path(configured) if configured else Path.cwd() / "reports"


def save_experiments(results: ExperimentResults, data: pd.DataFrame, folder: Path) -> None:
    """Write every experiment table, with a manifest that says what they were made from.

    The scikit-learn version is a record for readers. Loading does not compare it, because every
    version that the project supports gives the same published table. CI checks that.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for field in fields(ExperimentResults):
        table = getattr(results, field.name)
        table.to_csv(folder / FILES[field.name], index=False, float_format="%.12g")
    manifest = {
        "code": code_fingerprint(),
        "data": data_fingerprint(data),
        "scikit-learn": sklearn.__version__,
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def load_saved_experiments(
    data: pd.DataFrame, folder: Path | None = None
) -> ExperimentResults | None:
    """Return the saved tables, or None when they are missing or out of date."""
    folder = folder or reports_folder()
    manifest_path = folder / MANIFEST
    paths = {name: folder / file_name for name, file_name in FILES.items()}
    if not manifest_path.exists() or not all(path.exists() for path in paths.values()):
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("code") != code_fingerprint() or manifest.get("data") != data_fingerprint(data):
        return None
    return ExperimentResults(**{name: pd.read_csv(path) for name, path in paths.items()})
