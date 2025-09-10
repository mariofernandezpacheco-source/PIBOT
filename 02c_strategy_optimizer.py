# 02c_strategy_optimizer.py — Optimizer con MLflow + vista global y por ticker para el Dashboard
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from tqdm import tqdm

# --- Rutas del proyecto
import settings as settings

S = settings.S
ROOT = Path(__file__).resolve().parent
CONFIG_DIR = Path(S.config_path)
DATA_DIR = Path(S.data_path)
LOGS_DIR = Path(S.logs_path)
CV_DIR = Path(getattr(S, "cv_dir", LOGS_DIR / "cv"))
CV_DIR.mkdir(parents=True, exist_ok=True)
OPT_DIR = LOGS_DIR / "optimizer"
OPT_DIR.mkdir(parents=True, exist_ok=True)

# Utils
from utils.io_utils import atomic_write_csv
from utils.logging_cfg import get_logger

LOGGER = get_logger("optimizer")


# =========================
# Helpers
# =========================
def _parse_csv_or_json_list(txt: str, cast=float):
    if not txt:
        return []
    txt = txt.strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, list):
            return [cast(x) for x in obj]
    except Exception:
        pass
    return [cast(x.strip()) for x in txt.split(",") if x.strip()]


def _exp_setup():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    exp_name = os.getenv("MLFLOW_EXPERIMENT", f"phibot/{getattr(S, 'strategy', 'default')}")
    mlflow.set_experiment(exp_name)
    return exp_name


def _tickers_from_file(name: str) -> list[str]:
    file_path = CONFIG_DIR / name
    if not file_path.exists():
        raise FileNotFoundError(f"No existe {file_path}")
    with open(file_path, encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip() and ln.strip().lower() != "ticker"]
    out, seen = [], set()
    for t in lines:
        tu = t.upper()
        if tu not in seen:
            seen.add(tu)
            out.append(tu)
    return out


def _cv_json_path(ticker: str, timeframe: str) -> Path:
    return CV_DIR / f"{ticker.upper()}_{timeframe}_cv.json"


# =========================
# Escenario
# =========================
@dataclass
class Scenario:
    period_name: str
    timeframe: str
    days: int | None = None
    date_from: str | None = None
    date_to: str | None = None
    tp: float = 1.0
    sl: float = 1.0
    time_limit: int = 16
    thresholds: list[float] = None
    model: str = "xgb"
    hparams: dict | None = None
    feature_set: str = "core"
    train_after_cv: bool = False

    def as_mlflow_params(self) -> dict:
        d = asdict(self).copy()
        d["thresholds"] = json.dumps(self.thresholds or [])
        return d


def _periods_from_args(args) -> list[tuple[str, dict]]:
    periods = []
    if args.days_grid:
        for d in _parse_csv_or_json_list(args.days_grid, int):
            periods.append((f"d{d}", {"days": int(d)}))
    if args.date_ranges:
        try:
            pairs = json.loads(args.date_ranges)
            for i, (start, end) in enumerate(pairs, 1):
                periods.append((f"{start}_to_{end}", {"date_from": start, "date_to": end}))
        except Exception as e:
            raise ValueError(
                '--date_ranges debe ser un JSON como [["2024-01-01","2024-06-30"],[...]]'
            ) from e
    if not periods:
        d = getattr(S, "days_of_data", 90)
        periods.append((f"d{d}", {"days": int(d)}))
    return periods


# =========================
# Core: ejecutar CV (03) y, opcionalmente, Training (04)
# =========================
def run_cv_for_ticker(ticker: str, timeframe: str, sc: Scenario) -> dict | None:
    """Llama a 03_time_series_cv.py con los overrides del escenario y parsea su JSON."""
    py = sys.executable
    cv_script = ROOT / "03_time_series_cv.py"
    args = [
        py,
        "-u",
        str(cv_script),
        "--ticker",
        ticker,
        "--timeframe",
        timeframe,
        "--tp",
        str(sc.tp),
        "--sl",
        str(sc.sl),
        "--time_limit",
        str(sc.time_limit),
        "--model",
        sc.model,
        "--feature_set",
        sc.feature_set,
        "--thresholds",
        json.dumps(sc.thresholds or []),
    ]
    if sc.hparams:
        args += ["--hparams", json.dumps(sc.hparams)]
    if sc.days is not None:
        args += ["--days", str(int(sc.days))]
    if sc.date_from:
        args += ["--date_from", sc.date_from]
    if sc.date_to:
        args += ["--date_to", sc.date_to]

    env = os.environ.copy()
    env["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = env.get(
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false"
    )
    try:
        subprocess.run(args, check=True, cwd=ROOT, env=env, capture_output=False)
    except subprocess.CalledProcessError:
        LOGGER.error("cv_subprocess_error", event="optimizer", ticker=ticker, exc_info=True)
        return None

    path = _cv_json_path(ticker, timeframe)
    if not path.exists():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj
    except Exception:
        return None


def train_single_ticker_after_cv(
    ticker: str, timeframe: str, sc: Scenario, inference_thr: float | None
):
    """Llama a 04_model_training.py para un solo ticker usando un fichero temporal."""
    py = sys.executable
    tr_script = ROOT / "04_model_training.py"
    with tempfile.TemporaryDirectory() as td:
        tfp = Path(td) / "one_ticker.txt"
        tfp.write_text(ticker + "\n", encoding="utf-8")
        args = [
            py,
            "-u",
            str(tr_script),
            "--timeframe",
            timeframe,
            "--tickers_file",
            str(tfp),
            "--tp",
            str(sc.tp),
            "--sl",
            str(sc.sl),
            "--time_limit",
            str(sc.time_limit),
            "--model",
            sc.model,
            "--feature_set",
            sc.feature_set,
        ]
        if sc.hparams:
            args += ["--hparams", json.dumps(sc.hparams)]
        if sc.days is not None:
            args += ["--days", str(int(sc.days))]
        if sc.date_from:
            args += ["--date_from", sc.date_from]
        if sc.date_to:
            args += ["--date_to", sc.date_to]
        if inference_thr is not None:
            args += ["--inference_threshold", str(float(inference_thr))]

        env = os.environ.copy()
        env["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = env.get(
            "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false"
        )
        try:
            subprocess.run(args, check=True, cwd=ROOT, env=env, capture_output=False)
        except subprocess.CalledProcessError:
            LOGGER.error("train_subprocess_error", event="optimizer", ticker=ticker, exc_info=True)


# =========================
# Optimizer principal
# =========================
def main():
    ap = argparse.ArgumentParser(
        description="Optimizer 02c — ejecuta grids de escenarios y loguea todo en MLflow."
    )
    ap.add_argument("--timeframe", default=str(getattr(S, "timeframe_default", "5mins")))
    ap.add_argument("--tickers_file", default="top_100_robustos.txt")
    ap.add_argument(
        "--max_tickers", type=int, default=None, help="limita nº de tickers por escenario (debug)"
    )

    ap.add_argument("--tp_grid", default="[1.0,1.2,1.5,1.8,2.0]")
    ap.add_argument("--sl_grid", default="[0.8,1.0,1.2,1.5]")
    ap.add_argument("--time_limit_grid", default="[16,32,48]")
    ap.add_argument("--threshold_grid", default="[0.6,0.65,0.7,0.75,0.8]")

    # periodos: o bien days_grid (CSV/json) o bien date_ranges (JSON de pares)
    ap.add_argument("--days_grid", default=None, help="p.ej. '60,120,180' o '[60,120]'")
    ap.add_argument(
        "--date_ranges",
        default=None,
        help='JSON p.ej. [["2024-01-01","2024-05-31"],["2024-06-01","2024-08-01"]]',
    )

    # ML y features
    ap.add_argument("--model", default="xgb", choices=["xgb", "rf", "logreg"])
    ap.add_argument("--hparams", default=None, help='JSON p.ej. {"max_depth":4,"n_estimators":400}')
    ap.add_argument("--feature_set", default="core", choices=["core", "core+vol", "all"])

    ap.add_argument(
        "--train_after_cv",
        action="store_true",
        help="entrena 04 por ticker tras CV con el threshold recomendado",
    )

    args = ap.parse_args()

    timeframe = args.timeframe
    tickers = _tickers_from_file(args.tickers_file)
    if args.max_tickers:
        tickers = tickers[: int(args.max_tickers)]

    exp_name = _exp_setup()
    client = MlflowClient()
    exp = client.get_experiment_by_name(exp_name)

    # Construye grid de escenarios
    periods = _periods_from_args(args)
    tp_list = _parse_csv_or_json_list(args.tp_grid, float)
    sl_list = _parse_csv_or_json_list(args.sl_grid, float)
    tl_list = _parse_csv_or_json_list(args.time_limit_grid, int)
    thr_list = _parse_csv_or_json_list(args.threshold_grid, float)
    hparams = None
    if args.hparams:
        try:
            hparams = json.loads(args.hparams)
        except Exception:
            hparams = None

    scenario_defs = []
    for (pname, pkwargs), tp, sl, tl in product(periods, tp_list, sl_list, tl_list):
        scenario_defs.append(
            Scenario(
                period_name=pname,
                timeframe=timeframe,
                thresholds=thr_list,
                tp=float(tp),
                sl=float(sl),
                time_limit=int(tl),
                model=args.model,
                hparams=hparams,
                feature_set=args.feature_set,
                train_after_cv=bool(args.train_after_cv),
                **pkwargs,
            )
        )

    print(f"Encontrados {len(scenario_defs)} escenarios. Tickers por escenario: {len(tickers)}")

    # CSV de resumen global y robustos
    summary_path = OPT_DIR / "comparativa_escenarios.csv"
    robust_path = OPT_DIR / "tickers_mas_robustos.csv"
    all_summaries = []
    robust_counter = Counter()

    # Loop de escenarios
    for sc in tqdm(scenario_defs, desc="Escenarios"):
        # Run padre (escenario)
        run_name = f"opt_{sc.period_name}_tp{sc.tp}_sl{sc.sl}_tl{sc.time_limit}"
        with mlflow.start_run(run_name=run_name) as parent:
            mlflow.set_tags(
                {
                    "phase": "optimizer",
                    "timeframe": timeframe,
                    "strategy": getattr(S, "strategy", "default"),
                    "period_name": sc.period_name,
                }
            )
            mlflow.log_params({**sc.as_mlflow_params(), "n_tickers": len(tickers)})

            # Métricas agregadas
            per_ticker_rows = []
            auc_pr_list, auc_roc_list, ev_mean_list = [], [], []
            folds_cov_list, nsamples_list = [], []

            # Itera tickers
            for t in tqdm(tickers, desc=f"Tickers {sc.period_name}", leave=False):
                t = t.upper()
                cv_obj = run_cv_for_ticker(t, timeframe, sc)
                if not cv_obj:
                    continue

                # Extrae métricas
                mm = cv_obj.get("metrics_mean", {}) or {}
                ev_stats = cv_obj.get("ev_at_recommended", {}) or {}
                best_thr = cv_obj.get("recommended_threshold", None)
                rec_by = cv_obj.get("recommended_by", None)
                n_samples = int((cv_obj.get("oof", {}) or {}).get("n_samples", 0))

                mean_pr = float(mm.get("pr_auc", float("nan")))
                mean_roc = float(mm.get("roc_auc", float("nan")))
                ev_mean = float(ev_stats.get("mean", float("nan")))
                folds_cov = int(ev_stats.get("folds_covered", 0))

                auc_pr_list.append(mean_pr)
                auc_roc_list.append(mean_roc)
                ev_mean_list.append(ev_mean)
                folds_cov_list.append(folds_cov)
                nsamples_list.append(n_samples)

                per_ticker_rows.append(
                    {
                        "ticker": t,
                        "pr_auc_mean": mean_pr,
                        "roc_auc_mean": mean_roc,
                        "ev_mean_at_thr": ev_mean,
                        "folds_covered": folds_cov,
                        "recommended_threshold": best_thr,
                        "recommended_by": rec_by,
                        "n_samples": n_samples,
                    }
                )

                # Run hijo (resumen por ticker) para la pestaña del dashboard
                with mlflow.start_run(run_name=f"trial_{t}", nested=True):
                    mlflow.set_tags(
                        {
                            "phase": "opt_trial",
                            "ticker": t,
                            "timeframe": timeframe,
                            "period_name": sc.period_name,
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "pr_auc_mean": mean_pr,
                            "roc_auc_mean": mean_roc,
                            "ev_mean_at_thr": ev_mean,
                            "folds_covered": folds_cov,
                            "n_samples": n_samples,
                        }
                    )
                    if best_thr is not None:
                        mlflow.log_params(
                            {
                                "recommended_threshold": float(best_thr),
                                "recommended_by": rec_by or "",
                            }
                        )
                    # Adjunta el JSON de CV como artefacto del child (facilita inspección)
                    try:
                        tmp = Path(tempfile.mkdtemp())
                        jpath = tmp / f"{t}_{timeframe}_cv.json"
                        jpath.write_text(json.dumps(cv_obj, indent=2), encoding="utf-8")
                        mlflow.log_artifact(str(jpath), artifact_path="cv")
                    except Exception:
                        pass

                # Entrenamiento opcional tras CV usando el threshold recomendado
                if sc.train_after_cv:
                    thr_to_use = best_thr if best_thr is not None else None
                    train_single_ticker_after_cv(t, timeframe, sc, thr_to_use)

            # Agregados del escenario
            def _nanmean(xs):
                xs = [
                    x
                    for x in xs
                    if (x is not None and not (isinstance(x, float) and math.isnan(x)))
                ]
                return float(np.mean(xs)) if xs else float("nan")

            pr_auc_avg = _nanmean(auc_pr_list)
            roc_auc_avg = _nanmean(auc_roc_list)
            ev_avg = _nanmean(ev_mean_list)
            cov_avg = _nanmean(folds_cov_list)

            # Métrica compuesta "score" (ajústala a tu gusto)
            score = (
                (0.6 * (0.0 if math.isnan(pr_auc_avg) else pr_auc_avg))
                + (0.2 * (0.0 if math.isnan(roc_auc_avg) else roc_auc_avg))
                + (0.2 * (0.0 if math.isnan(ev_avg) else ev_avg))
            )

            mlflow.log_metrics(
                {
                    "pr_auc_mean_avg": pr_auc_avg,
                    "roc_auc_mean_avg": roc_auc_avg,
                    "ev_mean_avg": ev_avg,
                    "folds_covered_avg": cov_avg,
                    "optimizer_score": score,
                }
            )

            # Artefacto con el detalle por ticker
            df_child = pd.DataFrame(per_ticker_rows)
            if not df_child.empty:
                tmpc = Path(tempfile.mkdtemp()) / f"optimizer_children_{sc.period_name}.csv"
                df_child.to_csv(tmpc, index=False)
                mlflow.log_artifact(str(tmpc), artifact_path="optimizer_children")

                # Acumula robustos: top tickers por ev_mean positivo
                top = (
                    df_child.sort_values("ev_mean_at_thr", ascending=False)
                    .query("ev_mean_at_thr > 0")
                    .head(100)["ticker"]
                    .tolist()
                )
                robust_counter.update(top)

            # Guarda resumen acumulado (para pestaña Optimizer)
            summary_row = {
                "scenario": run_name,
                "period_name": sc.period_name,
                "timeframe": timeframe,
                "tp_multiplier": sc.tp,
                "sl_multiplier": sc.sl,
                "time_limit_candles": sc.time_limit,
                "threshold_grid": json.dumps(sc.thresholds or []),
                "model": sc.model,
                "feature_set": sc.feature_set,
                "n_tickers": len(tickers),
                "pr_auc_mean_avg": pr_auc_avg,
                "roc_auc_mean_avg": roc_auc_avg,
                "ev_mean_avg": ev_avg,
                "folds_covered_avg": cov_avg,
                "optimizer_score": score,
                "mlflow_parent_run_id": (
                    mlflow.active_run().info.run_id if mlflow.active_run() else ""
                ),
            }
            all_summaries.append(summary_row)

            # Escribe/actualiza CSVs
            summary_df = pd.DataFrame(all_summaries).sort_values("optimizer_score", ascending=False)
            atomic_write_csv(summary_df, summary_path, index=False, float_format="%.6f")
            robust_df = pd.DataFrame(
                robust_counter.most_common(100), columns=["ticker", "freq_top100_evpos"]
            )
            atomic_write_csv(robust_df, robust_path, index=False)

    print(
        "\n✅ Optimización finalizada. Revisa la pestaña 'Optimizer' del dashboard y el experimento MLflow."
    )
    print(f"   Resumen: {summary_path}")
    print(f"   Tickers robustos: {robust_path}")


if __name__ == "__main__":
    main()
