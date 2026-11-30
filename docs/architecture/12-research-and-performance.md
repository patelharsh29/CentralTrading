# Research and performance engineering

This doc covers the engineering *around* the models: running the paper beta
safely, finding concurrency bugs, researching models without fooling
yourself, sizing positions, and when hardware acceleration helps. Every
number here was measured on this project's data and hardware on
2026-11-30:

* a 2019 Intel MacBook Pro with 12 threads and an AMD GPU (Metal/MPS);
* Docker running Postgres 16;
* Alpaca daily bars and news.

## 1. Paper beta setup

| Change | Why |
|---|---|
| **Index mode.** The auto-trader follows the ML model if its out-of-sample record passes `has_skill`, else the factor rules if *they* pass, else it holds the benchmark (SPY / BTC). The rule (`autotrader.service.choose_mode`) was fixed before looking at results. | Trading a ranking that hasn't beaten the market is worse for the user than holding the market. Choosing whichever method merely *looked* best would be selection on noise. On real data today, stocks run in index mode and crypto runs the ML ensemble. |
| **Options auto-trader marked "coming soon."** The page states its three launch criteria: beat buy & hold after costs out of sample, on SPY, QQQ and IWM, and survive a March-2020-style crash. | The bar is set before the work, not after. |
| **Only the worker trains models.** The worker runs the model build in a second thread. A per-market lock with a double-checked staleness test means a model is never built twice. The build state is stored in the database, so the API can show a build happening in another process. | A model build takes minutes of CPU. Inside the API it would slow every request. On the worker's trading thread it would delay stop-loss checks. |
| **`FLAG_OPEN_BETA`** gives everyone the hidden `beta` plan. | Every paper feature is free, but chat keeps the Free tier's 30 messages a day, because each message is a paid API call and paper trades cost nothing. |
| **Docker stack verified on Postgres.** The setup is api, worker, db, redis and web. It gained a `.dockerignore`, `libgomp` for LightGBM/XGBoost, and a writable shared `CT_DATA_DIR` volume. | It's the same stack you would deploy. |

## 2. Concurrency: found by load testing

`backend/scripts/loadtest.py` opens N live-portfolio streams from one asyncio
event loop. Many idle long-lived connections are what async is for, so one
thread can simulate hundreds of users.

| Users | Before | After |
|---|---|---|
| 1 | ticks every 3.0 s | same |
| 50 | **0/50 streams got a tick** (pool exhausted) | 50/50, p95 gap 3.25 s |
| 200 | **30/200, then a deadlock** | 200/200, p95 gap 3.32 s |
| 500 | not run | 500/500, p95 gap 3.22 s, first tick p95 4.5 s, 0 errors |

Three bugs, three classic lessons:

1. **A request-scoped session held for a stream's lifetime.** FastAPI keeps
   a `yield` dependency open until the response finishes, and a stream
   finishes when the user closes the tab. 15 open screens therefore held all
   15 pooled connections, and every tick waited 30 s for one. Fix: streams
   authenticate with `current_user_id`, which takes a connection and gives it
   back in the same step. Chat replies also release their connection before
   streaming.
2. **Thread-pool vs connection-pool deadlock.** FastAPI runs sync
   dependencies and the endpoint as *separate* hops on a 40-thread pool.
   - A request loads the user, holding a connection, then needs a thread to
     run the endpoint that would release it.
   - With 200 arrivals, 15 requests held connections waiting for threads,
     while 40 threads waited for connections.
   - That's the textbook two-resource deadlock: each resource taken in a
     different order. Postgres showed it directly: 15 connections "idle in
     transaction" after `SELECT users`.
   - Fix: keep the pool at least as large as the thread pool
     (`DB_POOL_SIZE + DB_MAX_OVERFLOW >= API_THREADS`). The app refuses to
     start if that's violated.
3. **Thundering herd on prices.** When the 5 s price cache expires, every
   open screen misses at once and each would fetch the same symbols. Fix:
   single-flight. The first thread to miss a symbol owns the fetch; the
   others wait on a `threading.Event` and read the cache. In a test, 20
   concurrent misses produce 1 request, and different symbols still fetch
   in parallel.

## 3. Research without fooling yourself (`ml/research/`)

* **Lockbox.** The last 12 months are cut out of all research. Rows whose
  21-day label would land inside the lockbox lose their label (purging), so
  research can't train on lockbox returns. Opening it is deliberate and
  logged; a second opening is flagged as "no longer clean".
* **Multiple-testing hurdles.** The best of N trials must beat a
  Bonferroni-adjusted t-stat and Harvey, Liu & Zhu's t ≥ 3. With 30 trials
  the hurdle is t ≥ 3.14, and a lucky t = 2.5 shrinks to 0.5.
* **Experiment tracking.** Every trial is logged with MLflow, stored in
  SQLite at `.data/mlflow.db`. Browse with
  `mlflow ui --backend-store-uri sqlite:///.data/mlflow.db`.
* **Tuning.** Optuna's TPE sampler searches one model family's
  hyperparameters, scored by walk-forward rank IC on the research window.

**Measured.** I ran 30 LightGBM trials on the 200 most liquid stocks, using
the research window that ends 2025-11-30:

* default settings: IC −0.005 (t −0.23);
* best trial: IC 0.006 (t 0.19);
* after correcting for 30 tries: t = 0.00. Not significant.

Tuning cannot create skill the features don't contain. The ranked
hyperparameter importances were `min_child_samples` 0.30, `learning_rate`
0.29, `reg_lambda` 0.16. The lever for stocks is new information
(fundamentals, longer news history), not hyperparameters.

## 4. Portfolio optimisation (`risk/optimizer.py`)

* **Optimiser.** Mean-variance with cvxpy (a convex problem, solved exactly):
  - alphas from scores, α = IC × σ × z (Grinold & Kahn);
  - Ledoit-Wolf shrunk covariance over 126 days;
  - a linear trading-cost penalty (Gârleanu & Pedersen);
  - constraints: the volatility target, a per-position cap, long only, no
    leverage.
* **Test.** It was compared with production inverse-vol sizing on the
  *same* out-of-sample crypto predictions, regime filter and costs
  (`scripts/compare_sizing.py`):

| Sizing | CAGR | Vol | Sharpe | Max DD | Turnover/yr | Avg holdings |
|---|---|---|---|---|---|---|
| Inverse-vol (production) | 19.0% | 29.0% | 0.74 | −36.5% | 19.5× | 5.5 |
| Mean-variance, IC 0.02 | 25.7% | 29.7% | 0.92 | −32.3% | 21.7× | 3.0 |
| Mean-variance, IC 0.05 | 25.8% | 29.9% | 0.92 | −32.4% | 23.5× | 3.0 |
| Mean-variance, IC 0.10 | 25.7% | 29.9% | 0.91 | −32.5% | 24.0× | 3.0 |

* **Reading the results.** The results barely depend on the assumed IC: the
  risk constraint binds, so only the *ratio* of alpha to risk matters.
  Mean-variance concentrates into about 3 coins.
* **Why production doesn't switch.** The Sharpe gain (0.18) is well inside
  the noise of a 4.8-year backtest: a Sharpe estimate's standard error is
  about 1/√years ≈ 0.46. Production keeps inverse-vol. Switching should
  wait for a lockbox test.

## 5. Parallel parameter sweeps in the C++ engine

`ct_engine sweep --grid key=v1,v2 ...` backtests every grid combination in
parallel:

* the bars are shared read-only, so no locks are needed;
* each job writes only its own result slot;
* threads claim jobs with one `std::atomic` counter (dynamic scheduling);
* `std::jthread` joins automatically.

Results come back in grid order, bit-identical for any thread count, which
the tests check.

Measured on 15 stocks × 10 years × 60 combinations:

| Threads | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| Time | 234 ms | 118 ms | 64 ms | 36 ms | 30 ms |
| Speedup | 1.0× | 1.98× | 3.7× | 6.5× | 7.8× |

Scaling is close to linear up to 8 threads. At 12, 60 jobs leave some
threads idle at the end, and memory bandwidth is shared. The best of the 60
settings had Sharpe 0.96, but it is the max of 60 tries, which is exactly
what §3's hurdles are for.

## 6. GPU: when it helps (`scripts/bench_gpu.py`)

`ml.zoo.torch_device()` picks CUDA, then MPS (Apple or AMD GPUs on macOS),
then CPU. `TorchMLP` keeps its data on the device and supports mixed
precision (`amp`) and `torch.compile`. FinBERT runs in fp16 on GPUs.

| Workload | CPU | GPU (MPS) |
|---|---|---|
| 4096² matmul, fp32 | 2.1 TFLOP/s | 5.7 TFLOP/s |
| 4096² matmul, fp16 | not run (no fast fp16 matmul on CPU) | 6.2 TFLOP/s |
| FinBERT, 256 headlines | 378 /s | 1,282 /s (fp16: 1,284 /s) |
| TorchMLP, 200k rows, batch 512 | **0.49 s** | 1.12 s |
| TorchMLP, 200k rows, batch 4096 | 0.17 s | 0.16 s |

* **Small kernels.** For our small network the CPU *wins* at batch 512.
  Each GPU kernel launch costs more than the arithmetic it does. At batch
  4096 the two tie. The apparent GPU speedup was really a batch-size
  speedup.
* **Big dense models.** A transformer like FinBERT is GPU-shaped, at 3.4×.
* **Half precision.** fp16 gives this AMD GPU nothing, because it has no
  tensor cores. On NVIDIA GPUs fp16/bf16 is typically 2–8× faster.
* **Timing GPU code.** Kernels run asynchronously, so stop the clock after
  `synchronize()`, and warm up first so compilation isn't counted.

## 7. Does news predict returns? FinBERT vs lexicon

`scripts/news_signal.py` checks whether news sentiment predicts returns:

* **Data.** 6,031 article-ticker pairs (2,265 ticker-days, 14 stocks) from
  2026-04-29 to 2026-11-29.
* **Signal.** News counts toward a day only if published before that day's
  16:00 New York close.
* **Significance.** The t-stat is clustered by day, because news on one day
  is correlated across stocks.

| Scorer | Horizon | Pooled IC | Daily IC | t |
|---|---|---|---|---|
| Lexicon | 1 day | −0.041 | −0.048 | −1.86 |
| FinBERT | 1 day | −0.028 | −0.028 | −1.16 |
| Lexicon | 5 days | −0.009 | 0.007 | 0.28 |
| FinBERT | 5 days | −0.037 | −0.001 | −0.02 |

* **Result.** Neither scorer predicts returns at any conventional
  significance level. The slight 1-day reversal matches Tetlock (2007):
  tone is partly priced in and reverses.
* **Scorer agreement.** FinBERT and the lexicon agree only moderately (0.58
  rank correlation), so FinBERT does read the news differently.
* **What's needed.** Seven months of news for 14 stocks can't detect an IC
  of a few hundredths. The prerequisite is longer news history. Free
  options are SEC EDGAR filings (it needs a contact email in the request
  header) and the GDELT archive.

## References

* Grinold & Kahn, *Active Portfolio Management* (2000).
* Ledoit & Wolf (2004), "Honey, I Shrunk the Sample Covariance Matrix".
* Gârleanu & Pedersen (2013), "Dynamic Trading with Predictable Returns and
  Transaction Costs".
* Markowitz (1952).
* Harvey, Liu & Zhu (2016), "...and the Cross-Section of Expected Returns".
* Holm (1979).
* Bailey & López de Prado (2014).
* Bergstra et al. (2011), the TPE sampler.
* Araci (2019), "FinBERT".
* Tetlock (2007).
* López de Prado, *Advances in Financial Machine Learning*, ch. 7 (purging).
