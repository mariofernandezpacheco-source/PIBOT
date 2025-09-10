# engine/run_backtest.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import settings as settings

S = settings.S

from engine.broker import SimBroker, SimConfig
from engine.data_handlers import BacktestDataHandler
from engine.loop import run_session_backtest
from engine.portfolio import Portfolio
from engine.strategy import MLFlowStrategy, StrategyConfig


def _tickers_from_file(path: Path) -> list[str]:
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and ln.strip().lower() != "ticker"
    ]
    out, seen = [], set()
    for t in lines:
        tu = t.upper()
        if tu not in seen:
            seen.add(tu)
            out.append(tu)
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Mini backtest.sh event-driven (C.1) con modelo MLflow."
    )
    ap.add_argument("--tickers_file", default="all_tickers.txt")
    ap.add_argument("--timeframe", default=str(getattr(S, "timeframe_default", "5mins")))
    ap.add_argument("--slippage_bps", type=float, default=1.0)
    ap.add_argument("--latency_ms", type=int, default=200)
    ap.add_argument(
        "--commission", type=float, default=float(getattr(S, "commission_per_trade", 0.0))
    )
    ap.add_argument("--outdir", default=str((S.logs_path / "backtests").as_posix()))
    args = ap.parse_args()

    cfg_path = Path(S.config_path) / args.tickers_file
    tickers = _tickers_from_file(cfg_path)

    data = BacktestDataHandler(tickers, timeframe=args.timeframe)
    strat = MLFlowStrategy(StrategyConfig(timeframe=args.timeframe))
    port = Portfolio()
    broker = SimBroker(
        SimConfig(
            commission_per_trade=args.commission,
            slippage_bps=args.slippage_bps,
            latency_ms=args.latency_ms,
        )
    )

    hist_buffer = {}
    artifacts = asyncio_run_safe(
        run_session_backtest(data, tickers, hist_buffer, port, broker, strat)
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # trades
    df_tr = pd.DataFrame(artifacts.trades)
    if not df_tr.empty:
        df_tr.to_csv(outdir / "trades.csv", index=False)
    # resumen simple
    (outdir / "summary.json").write_text(json.dumps(artifacts.summary, indent=2), encoding="utf-8")
    print("✅ Backtest terminado. Archivos en:", outdir)


def asyncio_run_safe(coro):
    import asyncio

    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        if loop.is_running():
            loop.stop()


if __name__ == "__main__":
    main()
