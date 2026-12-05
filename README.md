# TrueMark

Valuation and calibrated uncertainty for bonds that rarely trade.

Yubi Engineering Campus Challenge, Problem 2 (Illiquid Asset Valuation & Uncertainty Calibration).

TrueMark gives a daily price for every bond in a universe, including ones that haven't traded in
months or ever, along with a confidence interval whose coverage is checked out-of-sample. On top of
that it can show which trades moved a mark, down-weight off-market prints, flag issuers the market
already prices below their rating, and answer investor questions like "is this quote fair?" or
"what do I lose if I sell today?".

```bash
make run          # build → fit → backtest → print report → serve dashboard on :8000  (Docker if present, else venv)
make evaluate     # full test-suite + backtest report, then exit (≈20 s)
```
Open **http://localhost:8000** (dashboard) and **http://localhost:8000/docs** (OpenAPI).
Run on your own data: `make run DATA=path/to/csv_dir`. Try a fresh, unseen market: `make run SEED=123`.

---

## 1. Motivation

Before building I read through how illiquid credit actually gets valued (Indian corporate bonds,
debt mutual funds, private credit) and what people complain about. These were the recurring issues
and what each one turned into:

| Real-world failure | Evidence | TrueMark feature |
|---|---|---|
| **Stale marks**: a bond that hasn't traded keeps its last price, with false precision | Most Indian corporate bonds rarely trade; investors hold to maturity (Motilal Oswal, Groww) | Dynamic factor filter: non-traded bonds learn from issuer/sector/market prints; uncertainty **grows with staleness** |
| **Same instrument, very different marks** | Managers' marks on the same private-credit loan averaged ~5 pts apart (PIMCO, 2025); one loan at 83.5 vs 97 | **Mark Dispute Arbiter** + **evidence attribution** ("which prints moved this mark, by how much") |
| **Ratings lag the market** | IL&FS rated AAA until weeks before default, then cut ~8 notches in days; fund MTM hits up to 25% | **Shadow ratings**: probability the market is pricing ≥2 notches below the agency |
| **Off-market / thin prints distort valuations** | SEBI waterfall requires agencies to identify and drop outlier trades | **Robust Kalman gating** with a provable influence bound + regime-break (CUSUM) detector |
| **Retail can't judge quotes or exits** | Early-exit quotes described as "embarrassingly low"; platforms earn via mark-ups; RFQ screens showed current yield instead of YTM (SEBI/NSE) | **Quote checker** (percentile in the calibrated print distribution, ₹ mark-up, yield-trap alert) and **Exit planner** |
| **Stale NAVs transfer wealth** | Franklin Templeton wound up 6 debt schemes (2020); gated funds pay redeemers at reported marks (Houlihan Lokey) | **Fund & NAV Lab**: correlated NAV band, stale-vs-fair NAV gap, ₹ transferred to redeemers, tracking error vs truth |

## 2. Architecture & execution flow

```
             ┌───────────────────────── src/truemark ─────────────────────────┐
 CSV / sim → │ data/      schema validation · simulator (known ground truth) · CSV I/O │
             │ bondmath/  day counts · schedules · price⇄yield⇄z-spread · calls/puts   │
             │            · duration/convexity/DV01/CS01  (deterministic, brentq 1e-14)│
             │ model/     robust Kalman over [market|sector|issuer|bond|term] states    │
             │            → adaptive conformal calibration (ACI) → monotone price map   │
             │ analytics/ shadow ratings · attribution · quote/dispute/exit · stress    │
             │            · new-issue pricing · news intervention · portfolio/NAV       │
             │ evaluation/ baselines (stale, SEBI-matrix, GBM quantile) · benchmark     │
             │ ai/        LLM client (Groq/Gemini/OpenRouter/Ollama, offline fallback)  │
             │            · term-sheet parser · news extractor · assistant · grounding  │
             │ service.py facade  →  api/ (FastAPI)  →  web/ (vanilla JS + Chart.js)    │
             └──────────────────────────────────────────────────────────────────────────┘
```

**Per business day (strictly causal):** predict (P += Q·Δt) → agency rating actions as soft
evidence → for each print: exact bond-math → log z-spread `y`; one-step predictive `(μ, S)`;
score `z=(y−μ)/√S` feeds conformal calibration *before* the update; CUSUM break test;
Huber-gated update → end-of-day: vectorised marks/variances for all bonds, conformal multipliers,
state snapshot. Hyper-parameters are chosen by MLE on the first 40% of history only; the rest is an
out-of-sample test set.

## 3. Feature list

**Valuation core.** Every bond, every day: median price, YTM, z-spread, 50/80/90/95/99% fair-value
and next-print bands, A–E confidence grade, abstention flag when uncertainty is too high, risk
measures, exact cash-flow table, daily marks CSV (like an agency valuation file).

**Dashboard (8 pages).** Market Overview (time-travel slider), Bond Lab (fan chart with prints,
flagged prints, regime breaks, simulated truth), Early Warning, Investor Desk, Fund & NAV Lab,
Calibration Lab (reliability diagram, PIT, ACI trace, staleness table, ablations), AI Studio,
Data & Scenarios (generate harsher markets or upload CSVs, re-fit live).

**AI layer** (kept off the pricing path)
- *Ask TrueMark*: tool-calling assistant (valuation, explain, quote, exit, stress, watchlist,
  calibration, dispute). LLM routes and phrases; rules do both when offline.
- *Term sheet → price*: LLM/regex extraction, cross-checked field-by-field, validated by
  constructing the `Bond`, priced from issuer → sector+rating → market evidence, plus **fair coupon at par**.
- *News → what-if*: headline → {direction, severity, confidence} → Kalman *intervention*
  (jump mean ∝ confidence, jump variance ∝ doubt) with sector contagion for severe events.
- *Valuation memo*: auditor-ready; LLM text is rejected by a **numeric grounding verifier** if it
  contains any number the engine didn't produce.

Enable a free LLM with any of `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OLLAMA_HOST`
(simplest: `cp .env.example .env` and paste the key after `GROQ_API_KEY=`; (`.env` is git- and docker-ignored). Without any key every feature still works through rule-based fallbacks.

## 4. Results (seed 7, out-of-sample, `reports/benchmark.txt`)

| Method | Next-print MAE (bps) | 90% coverage | Kupiec p |
|---|---|---|---|
| **TrueMark** | **11.2** | **89.4%** | 0.54 |
| Kalman, Gaussian intervals | 11.2 | 88.0% | 0.048 |
| Last-trade carry (stale) | 15.8 | – | – |
| SEBI-style matrix | 18.3 | – | – |
| GBM quantile regression | 18.6 | 76.2% | 0.000 |

True-value error on all bond-days 13.6 vs 20.7 bps (stale); never-traded bonds 27.6 vs 39.8 bps
with 98% coverage; an off-market print moves the mark 2.9 bps (stale: 91 bps); shadow ratings caught
3/3 distressed issuers a median 69 business days before the agency cut. `make bench` repeats this on 8
unseen/adversarial scenarios (toxic flow, liquidity drought, 2× noise, contagion) and a scaling sweep.

## 5. Tests (`make test`, 51 tests)

`tests/test_bondmath.py` (day counts, schedules, par/zero closed forms, Hypothesis round-trips,
monotonicity, call ≤ bullet ≤ put), `tests/test_invariants.py` (determinism, **no look-ahead**,
bounded influence, interval ordering, honest staleness, order invariance, finite outputs, calibration
on an unseen seed, abstention, portfolio bounds, ACI coverage under regime shift and adversarial
sequences), `tests/test_data_ai_api.py` (schema rejection, CSV round-trip parity, AI fallbacks,
grounding verifier, API contracts and validation, assistant routing).

## 6. Data formats

`bonds.csv` `isin,issuer,sector,rating,coupon_pct,maturity,issue_date,frequency,daycount,issue_size_cr[,call_date,call_price]`
· `trades.csv` `trade_id,date,isin,clean_price,size_cr` · `curve.csv` `date,beta0,beta1,beta2,tau`
(or long form `date,tenor,yield`) · `ratings.csv` `date,issuer,rating[,agency]`. Sample: `data/sample/`.

## 7. Repository layout

```
README.md  SUBMISSION.md  Dockerfile  Makefile  pyproject.toml  requirements*.txt  requirements.lock
src/truemark/{bondmath,data,model,analytics,evaluation,ai,api,web}/  service.py  cli.py
tests/     data/sample/     reports/ (generated)
```

## Sources consulted
SEBI waterfall valuation circular & CRISIL/NSE corporate-bond valuation methodologies; PIMCO
"Daily pricing is not daily liquidity"; Houlihan Lokey "Understanding fair value in private credit"
(2026); Bloomberg on Apollo/KKR mark gaps; AQR "Volatility Laundering"; Business Standard / ThePrint
on IL&FS rating lag; Morningstar/freefincal on Franklin Templeton; Groww/Motilal Oswal/Pocketful on
Indian bond liquidity; review sites on OBPP RFQ/current-yield disclosure; Gibbs & Candès (2021) ACI.
