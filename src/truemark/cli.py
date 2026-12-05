"""Command-line entry point.

  python -m truemark run      [--seed 7 | --data DIR] [--port 8000] [--no-serve]
  python -m truemark bench    [--seeds 5]      multi-scenario robustness + scaling
  python -m truemark export   --out DIR        write the sample data set as CSV
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def _fmt_report(rep: dict) -> str:
    L = []
    L.append(f"Data: {rep['n_bonds']} bonds, {rep['n_trades_total']} prints, {rep['n_days']} business days; "
             f"hyper-params fit on first {rep['fit_end_day']} days, {rep['n_test_trades']} out-of-sample prints.")
    L.append("")
    L.append(f"{'Method':45s} {'MAE bps':>8s} {'RMSE':>8s} {'Cov90':>7s} {'Width90':>8s} {'Kupiec p':>9s}")
    for k, v in rep["next_trade"].items():
        cov = f"{v['coverage_90']:.3f}" if "coverage_90" in v else "  -  "
        wid = f"{v['width_90_bps']:.1f}" if "width_90_bps" in v else "  -  "
        kp = f"{v['kupiec_90']['p_value']:.3f}" if "kupiec_90" in v else "  -  "
        L.append(f"{k:45s} {v['mae_bps']:8.2f} {v['rmse_bps']:8.2f} {cov:>7s} {wid:>8s} {kp:>9s}")
    L.append("")
    L.append("Calibration (conformal vs Gaussian coverage):")
    for c in rep["calibration"]:
        L.append(f"  nominal {c['level']:.2f}: conformal {c['conformal_coverage']:.3f}  gaussian "
                 f"{c['gaussian_coverage']:.3f}  Kupiec p={c['kupiec']['p_value']:.3f}")
    if "latent_truth" in rep:
        lt = rep["latent_truth"]
        L.append("")
        L.append(f"Latent fair value (all bonds x all test days): TrueMark MAE {lt['truemark_mae_bps']:.2f} bps vs "
                 f"stale-mark {lt['stale_mark_mae_bps']:.2f} bps")
        if "never_traded_truemark_mae_bps" in lt:
            L.append(f"  never-traded bonds: TrueMark {lt['never_traded_truemark_mae_bps']:.2f} vs stale "
                     f"{lt['never_traded_stale_mae_bps']:.2f} bps; 90% coverage {lt['never_traded_coverage_90']:.3f}")
    if "manipulation" in rep:
        mp = rep["manipulation"]
        L.append(f"Manipulation: median mark move from an off-market print {mp.get('truemark_median_move_bps', 0):.1f} bps "
                 f"(stale mark {mp.get('last_trade_median_move_bps') or 0:.1f}); flag recall {mp['flag_recall']:.2f}, "
                 f"precision {mp['flag_precision']:.2f}")
    if "early_warning" in rep:
        ew = rep["early_warning"]
        L.append(f"Early warning: {ew['detected']}/{ew['n_distressed']} distressed issuers flagged, median lead "
                 f"{ew['median_lead_business_days']} business days before agency cut; healthy issuers alerted: "
                 f"{len(ew['false_alarm_issuers'])}/{ew['n_healthy_issuers']}")
    t = rep["timings"]
    L.append(f"Timing: bond math {t['bond_math_s']:.2f}s, calibration {t['calibration_s']:.2f}s, filter "
             f"{t['filter_s']:.2f}s ({t['us_per_trade_update']:.0f} us/print), benchmark {t['benchmark_s']:.2f}s")
    return "\n".join(L)


def cmd_run(a) -> None:
    from .data.io import load_market_dir
    from .data.simulator import SimConfig, simulate_market
    from .service import TrueMarkService
    t0 = time.perf_counter()
    market = load_market_dir(a.data) if a.data else simulate_market(SimConfig(seed=a.seed))
    svc = TrueMarkService(market)
    rep = svc.benchmark
    os.makedirs("reports", exist_ok=True)
    from .api.server import clean
    with open("reports/benchmark.json", "w") as f:
        json.dump(clean(rep), f, indent=2)
    text = _fmt_report(rep)
    with open("reports/benchmark.txt", "w") as f:
        f.write(text + "\n")
    print("=" * 96)
    print("TrueMark - illiquid bond valuation with calibrated uncertainty")
    print("=" * 96)
    print(text)
    print(f"\nEnd-to-end build + backtest: {time.perf_counter() - t0:.1f}s  (reports/benchmark.json written)")
    if a.no_serve:
        return
    import uvicorn
    from .api.server import create_app
    print(f"\nDashboard: http://localhost:{a.port}   API docs: http://localhost:{a.port}/docs\n")
    uvicorn.run(create_app(svc), host=a.host, port=a.port, log_level="warning")


def cmd_bench(a) -> None:
    from dataclasses import replace
    from .data.simulator import SimConfig, simulate_market
    from .evaluation.benchmark import run_benchmark
    from .model.engine import MarkEngine
    scenarios = []
    for s in range(a.seeds):
        scenarios.append(("base", SimConfig(seed=100 + s)))
    scenarios += [
        ("toxic: 10% off-market prints", SimConfig(seed=201, outlier_rate=0.10)),
        ("drought: 0.3x liquidity", SimConfig(seed=202, liquidity_scale=0.3)),
        ("noisy: 2x print noise", SimConfig(seed=203, noise_scale=2.0)),
        ("no stress event", SimConfig(seed=204, stress_event=False)),
        ("contagion: 8 distressed", SimConfig(seed=205, n_distressed=8)),
    ]
    rows = []
    for name, cfg in scenarios:
        m = simulate_market(cfg)
        r = MarkEngine().run(m)
        rep = run_benchmark(r, include_gbm=False, ablations=False)
        tm = rep["next_trade"]["TrueMark (robust Kalman + ACI)"]
        lt = rep["next_trade"]["Last-trade carry (stale mark)"]
        rows.append({"scenario": name, "seed": cfg.seed, "n_test": rep["n_test_trades"],
                     "tm_mae": tm["mae_bps"], "stale_mae": lt["mae_bps"], "cov90": tm["coverage_90"],
                     "cov99": rep["calibration"][-1]["conformal_coverage"],
                     "latent_mae": rep["latent_truth"]["truemark_mae_bps"],
                     "latent_stale": rep["latent_truth"]["stale_mark_mae_bps"],
                     "latent_cov90": rep["latent_truth"]["coverage"][2]["coverage"],
                     "manip_move": rep.get("manipulation", {}).get("truemark_median_move_bps"),
                     "ew": f"{rep['early_warning']['detected']}/{rep['early_warning']['n_distressed']}",
                     "lead": rep["early_warning"]["median_lead_business_days"]})
        print(f"{name:32s} MAE {tm['mae_bps']:6.2f} vs stale {lt['mae_bps']:6.2f} | cov90 {tm['coverage_90']:.3f} "
              f"cov99 {rows[-1]['cov99']:.3f} | latent {rows[-1]['latent_mae']:.2f} vs {rows[-1]['latent_stale']:.2f} "
              f"(cov90 {rows[-1]['latent_cov90']:.3f}) | EW {rows[-1]['ew']} lead {rows[-1]['lead']}", flush=True)
    scale = []
    for n_iss in (48, 96, 192):
        m = simulate_market(SimConfig(seed=300, n_issuers=n_iss))
        t0 = time.perf_counter()
        r = MarkEngine().run(m, calibrate=False)
        dt = time.perf_counter() - t0
        n_state = r.x_hist.shape[1]
        t1 = time.perf_counter()
        for _ in range(20):
            r.valuation(m.bonds[0].isin, len(m.dates) - 1, with_risk=False)
        val_ms = (time.perf_counter() - t1) / 20 * 1000
        scale.append({"issuers": n_iss, "bonds": len(m.bonds), "state_dim": n_state, "prints": len(m.trades),
                      "filter_s": r.timings["filter_s"], "us_per_print": r.timings["us_per_trade_update"],
                      "single_valuation_ms": val_ms, "total_s": dt})
        print(f"scale: {n_iss} issuers / {len(m.bonds)} bonds / state {n_state}: filter {r.timings['filter_s']:.2f}s "
              f"({r.timings['us_per_trade_update']:.0f} us/print), valuation {val_ms:.2f} ms", flush=True)
    os.makedirs("reports", exist_ok=True)
    with open("reports/robustness.json", "w") as f:
        json.dump({"scenarios": rows, "scaling": scale}, f, indent=2, default=float)


def cmd_export(a) -> None:
    from .data.io import export_market_dir
    from .data.simulator import SimConfig, simulate_market
    m = simulate_market(SimConfig(seed=a.seed))
    export_market_dir(m, a.out)
    print(f"wrote {len(m.bonds)} bonds / {len(m.trades)} trades to {a.out}")


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines). Never overrides real env vars; never logged."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def main(argv=None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="truemark")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--data", default=None, help="directory with bonds/trades/curve/ratings CSV")
    r.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    r.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    r.add_argument("--no-serve", action="store_true")
    r.set_defaults(fn=cmd_run)
    b = sub.add_parser("bench")
    b.add_argument("--seeds", type=int, default=3)
    b.set_defaults(fn=cmd_bench)
    e = sub.add_parser("export")
    e.add_argument("--out", default="data/sample")
    e.add_argument("--seed", type=int, default=7)
    e.set_defaults(fn=cmd_export)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
