# utils/mlflow_utils.py
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.models import infer_signature

from settings import S


def _get_mlflow():
    try:
        import mlflow

        return mlflow
    except Exception:
        return None


def mlflow_available() -> bool:
    return bool(_get_mlflow() and S.mlflow_enabled)


def start_run(run_name: str, tags: dict[str, str] | None = None, nested: bool | None = None):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return None  # no-op

    if S.mlflow_tracking_uri:
        mlflow.set_tracking_uri(S.mlflow_tracking_uri)
    mlflow.set_experiment(S.mlflow_experiment)

    _tags = dict(S.mlflow_tags or {})
    if tags:
        _tags.update(tags)
    return mlflow.start_run(
        run_name=run_name, tags=_tags, nested=S.mlflow_nested if nested is None else nested
    )


def log_params(params: dict[str, Any]):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return
    # convierte Path/objetos raros a str/float/int
    flat = {}
    for k, v in params.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            flat[k] = v
        else:
            flat[k] = str(v)
    mlflow.log_params(flat)


def log_metrics(metrics: dict[str, float]):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return
    clean = {k: float(v) for k, v in metrics.items() if v is not None}
    if clean:
        mlflow.log_metrics(clean)


def log_artifact(path: Path, artifact_path: str | None = None):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return
    if path and Path(path).exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_dict(obj: dict, filename: str, artifact_subdir: str = ""):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return
    tmp = Path("03_logs") / "tmp_mlflow"
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / filename
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(p), artifact_path=artifact_subdir or None)


def end_run(status: str = "FINISHED"):
    mlflow = _get_mlflow()
    if not (mlflow and S.mlflow_enabled):
        return
    mlflow.end_run(status=status)


def setup_mlflow(experiment_name: str):
    uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def log_config_and_data_fingerprint(config_path: str, dataset_paths: list[str]):
    if config_path and os.path.exists(config_path):
        mlflow.log_artifact(config_path, artifact_path="config")
        mlflow.set_tag("config_sha256", file_sha256(config_path))
    if dataset_paths:
        hashes = {p: file_sha256(p) for p in dataset_paths if os.path.exists(p)}
        mlflow.log_dict(hashes, artifact_file="data/hashes.json")


def log_dataset_splits(train_idx, val_idx, artifact_dir="data/splits"):
    train_file = "train_index.csv"
    val_file = "val_index.csv"
    train_idx.to_series().to_csv(train_file, index=False)
    val_idx.to_series().to_csv(val_file, index=False)
    mlflow.log_artifact(train_file, artifact_path=artifact_dir)
    mlflow.log_artifact(val_file, artifact_path=artifact_dir)


def log_plots(figures: dict[str, matplotlib.figure.Figure]):
    # figures: {"roc.png": fig1, "pr.png": fig2, ...}
    for fname, fig in figures.items():
        fig.savefig(fname, bbox_inches="tight")
        mlflow.log_artifact(fname, artifact_path="plots")


def log_model_with_signature(model, X_sample, proba=True, name=None, register=False):
    sig = None
    try:
        y_sample = model.predict_proba(X_sample) if proba else model.predict(X_sample)
        sig = infer_signature(X_sample, y_sample)
    except Exception:
        pass
    kwargs = {"artifact_path": "model", "signature": sig, "input_example": X_sample.head(5)}
    if register and name:
        kwargs["registered_model_name"] = name
    mlflow.sklearn.log_model(model, **kwargs)


def best_child_by(metric: str, higher_is_better=True) -> str | None:
    client = MlflowClient()
    run = mlflow.active_run()
    if not run:
        return None
    runs = client.search_runs(
        [run.info.experiment_id],
        f"tags.mlflow.parentRunId = '{run.info.run_id}'",
        max_results=10000,
        order_by=[f"metrics.{metric} {'DESC' if higher_is_better else 'ASC'}"],
    )
    return runs[0].info.run_id if runs else None
