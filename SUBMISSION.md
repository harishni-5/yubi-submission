**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Harishni Arulvasagam
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT) | 23BDS1070
**GitHub Repository Link:** https://github.com/harishni-5/yubi-submission
**Target Commit Hash:** f01eac217808d36597ea9738b8116eeb19733115 (code commit; the following docs-only commit that records this hash is the submitted HEAD)

### 1. Problem Definition
Most bonds rarely trade, yet funds and investors need daily prices. Industry practice (carry the last print, or a rating×tenor matrix) gives false precision, lags credit events (IL&FS was AAA weeks before default), is moved by single off-market prints, and lets managers mark one asset points apart. Goal: a point estimate **plus a confidence statement that is provably honest out-of-sample**.

### 2. Solution Approach with use case
1. Load bonds, prints, the risk-free curve and agency ratings (CSV or simulator).
2. Every day each bond receives a median price, YTM, z-spread, 50–99% bands and an A–E grade; uncertainty widens with staleness; high uncertainty triggers abstention.
3. Users drill into evidence ("which prints moved this mark"), shadow ratings, quote fairness, exit timing, stress, NAV dilution, or ask the AI assistant.

**Trade-offs:** a structural state-space model over a black box (explainable, causal, covers never-traded bonds; GBM is benchmarked); conformal calibration over trusting Gaussian variances; a simulator with known truth as the main test bed, because real data never reveals a non-traded bond's true value. CSV ingestion runs the same pipeline on real data.

### 3. User Interface Design
FastAPI + plain-JS dashboard: Market Overview (time-travel), Bond Lab fan chart, Early Warning, Investor Desk, Fund & NAV Lab, Calibration Lab, AI Studio, Data & Scenarios; OpenAPI at `/docs`.

### 4. System Architecture & Technical Approach
Observation: `y = log s = m + f_sector + u_issuer + c_bond + b·log(T/3) + ε`, `ε ~ N(0, θ_r(r0² + r1²/size))`; factors are random walks. A Kalman filter with sparse 5-entry observation vectors (O(n²) per print) gives posteriors for every bond, including never-traded ones via shared factors. Robustness: Huber gating bounds any print's influence to `k·√(HPHᵀ)`; per-issuer CUSUM separates isolated manipulation from genuine repricing. Agency actions are soft observations; rating→spread priors are estimated from data, not hard-coded. Calibration: one-step standardised scores feed Adaptive Conformal Inference with asymmetric quantiles. Prices map through the strictly monotone spread→price function, so quantiles transfer exactly. Bond math: five day-counts, stubs, call/put workouts, XIRR and ICMA conventions, Brent solvers at 1e-14.

### 5. Invariants, Concurrency & Edge Conditions
Tested in `tests/test_invariants.py`: determinism; **no look-ahead** (truncating the future leaves past marks identical to 1e-10); bounded print influence; band nesting 99⊇90⊇50∋median; variance never shrinks without information; same-day order invariance; finite outputs; coverage on an unseen seed; ACI coverage under variance jumps and adversarial sequences; abstention; portfolio σ bounds. Edge cases: matured bonds, zero coupons, leap years, unsolvable prices, invalid uploads, LLM failures. A re-entrant lock guards model reloads.

### 6. Empirical Benchmarks & Performance Metrics
Seed 7: 94 bonds, 1,622 prints, 500 days; fitted on the first 200 days; 943 test prints.

| Method | MAE bps | 90% cov. | Kupiec p |
|---|---|---|---|
| TrueMark | **11.2** | **89.4%** | 0.54 |
| Gaussian Kalman | 11.2 | 88.0% | 0.048 |
| Stale last trade | 15.8 | – | – |
| SEBI-style matrix | 18.3 | – | – |
| GBM quantile | 18.6 | 76.2% | 0.000 |

Coverage at 50/80/90/95/99%: 50.5/80.0/89.4/94.5/98.5. True-value MAE 13.6 vs 20.7 bps (stale); never-traded bonds 27.6 vs 39.8 bps. A manipulative print moves the mark 2.9 bps (stale: 91); flag recall 91%. Shadow ratings caught 3/3 distressed issuers a median 69 days before the agency. Across 8 unseen/adversarial scenarios TrueMark beat stale marks every time; 90% coverage stayed within 87.8–91.4%. Speed: 141 µs/print; build+backtest 6 s (laptop, Python 3.12).

### 7. Trade-Off Analysis & Scalability Limits
Dense covariance is O(n²) per print: 643 µs at 192 issuers (state 588); at 10× (~5,000 states) P is 200 MB and updates are ms-bound. Remediation: block-diagonal sector filters with a low-rank market factor, sparse information-form updates, sector sharding behind a queue, and rolling-window attribution ledgers. Conformal guarantees are marginal, not per-bond. Under a 0.3× liquidity drought, early warning caught 1/3, which is the real limit of market-implied signals.

### 8. AI Assistance Audit Log
Tools: Claude (Anthropic) via Claude Code for code and docs, verified by tests. Flaws caught:
- **Street yield convention:** generated code used `f·t_ACT/365` as the discount exponent, so a par bond priced 99.967. Caught by `test_par_bond_prices_at_par_street_convention`; fixed with ICMA fractional periods (`w, w+1, …`).
- **Non-determinism:** sample portfolio sizes used Python `hash()`, which is salted per process; replaced with a deterministic digest and set `PYTHONHASHSEED=0`.
- **News model:** headlines treated as level measurements moved marks ~1 bp on a 2-notch downgrade; re-modelled as a Kalman intervention.
- **Overclaim:** stale books were *not* smoother in our data, so we report tracking error vs truth instead of "volatility laundering".
