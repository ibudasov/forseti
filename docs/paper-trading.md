# Paper Trading Integration (Forseti -> Alpaca Paper -> TradingView)

TradingView's built-in Paper Trading simulator does not expose a public REST or
WebSocket API for external order placement. Instead, Forseti integrates with
**Alpaca Paper Trading** (`https://paper-api.alpaca.markets`), which connects
natively to TradingView's **Trading Panel**. Any bracket order submitted by
`scripts/paper_trading` appears directly on your TradingView charts with its
entry limit, stop-loss, and take-profit lines.

## 1. One-time Setup

1. Create a free Paper-Only account at [Alpaca](https://app.alpaca.markets/)
   (open globally, including the EU; defaults to $100,000 virtual cash).
2. In the **Paper Trading** dashboard, generate a **Paper API Key** and
   **Secret Key** and add them to your local `.env` (or export them in your
   shell environment, e.g. `~/.zshrc` — `make paper-trade` and `make paper-status`
   forward both):
   ```dotenv
   ALPACA_PAPER_API_KEY=your-paper-key-id
   ALPACA_PAPER_API_SECRET=your-paper-secret-key
   ALPACA_PAPER_BASE_URL=https://paper-api.alpaca.markets
   ```
3. In [TradingView](https://www.tradingview.com/):
   - Open any chart and expand the **Trading Panel** at the bottom.
   - Select **Alpaca** -> **Connect** and authorize your **Paper Trading**
     account.
   - Open orders and positions submitted by the script will appear immediately
     in the Trading Panel and on your charts.

## 2. How Forseti Responses Map to Bracket Orders

Only recommendations with `decision == "trade"` generate an order (`watchlist`,
`no_trade`, and screening errors are explicitly skipped).

| Forseti field | Alpaca Paper v2 order field | Notes |
| --- | --- | --- |
| `ticker` | `symbol` | Uppercase US equity ticker |
| `entry_range[1]` (`entry_high`) | `type="limit"`, `limit_price` | Matches the price anchor used by `app/services/risk.py` |
| `stop_loss` | `stop_loss.stop_price` | Market stop leg on trigger |
| `take_profit[0]` (TP1) | `take_profit.limit_price` | `take_profit[1]` (TP2) is printed for reference only |
| `position_size_eur` | `qty = floor(position_size_eur / entry_high)` | Whole shares only (Alpaca forbids fractional bracket orders; recovers the integer share count computed in `app/services/risk.py`) |
| `trace_id` / screening hash | `client_order_id` | Deterministic idempotency key (<= 128 chars) |
| `time_stop_at` | Printed reminder only | Thesis reassessment date; **not** sent as broker order expiry (see `docs/time-stop.md`) |

Default `time_in_force` is `gtc` (configurable via `tif=day` / `--time-in-force day`),
so filled bracket take-profit and stop-loss legs persist across trading days. At
the start of each `paper-trade` / `execute_signals` run (as well as
`run_screen_and_trade`), unfilled Forseti `gtc` buy limit parent orders that
have remained open for `>= 2` XNYS trading sessions (`DEFAULT_STALE_GTC_SESSIONS = 2`,
configurable via `--stale-gtc-sessions` or suppressed via `--no-manage-lifecycle`)
are automatically canceled so missed gap-ups free portfolio slots and re-price
cleanly without touching filled bracket `sell` TP/SL legs, partial fills, or
non-Forseti orders.

## 3. Safety Guards

- **Dry-run by default:** Without `execute=1` / `--execute`, the script never
  calls `POST /v2/orders`.
- **Paper-only URL enforcement:** `ALPACA_PAPER_BASE_URL` is strictly restricted
  to `https://paper-api.alpaca.markets`; live `https://api.alpaca.markets` and
  arbitrary hosts are unconditionally rejected.
- **Bracket geometry check:** Validates `0 < stop_loss <= limit_price - $0.01`
  and `take_profit[0] >= limit_price + $0.01`, plus whole-share `qty >= 1`,
  before contacting the broker.
- **Duplicate protection:** Queries open positions (`GET /v2/positions`) and
  open orders (`GET /v2/orders?status=open`) and skips tickers that already have
  an open position or order (override explicitly with `allow_duplicate=1` /
  `--allow-duplicate`).
- **Buying-power check:** On `--execute`, verifies the paper account is `ACTIVE`
  and unblocked, and checks estimated notional cost against remaining buying
  power across a batch.
- **Stale GTC parent-order reconciliation:** Before duplicate/slot checks in both
  `execute_signals` (`paper-trade`) and `run_screen_and_trade` (`paper-screen-trade`),
  unfilled `new`/`accepted`/`pending_new` Forseti GTC buy limit orders older than
  `--stale-gtc-sessions` (default `2` XNYS sessions) are previewed in dry-run
  mode and canceled when `--execute` is set, refreshing open orders before
  computing duplicate locks and `PortfolioRiskSnapshot`. Pass
  `--no-manage-lifecycle` to disable stale-GTC cancellation.
- **Portfolio risk governance (`#310`):** Before admitting new trades, builds a
  live broker-backed `PortfolioRiskSnapshot` from `GET /v2/account`,
  `GET /v2/positions`, `GET /v2/orders?status=open&nested=true`, and
  `Security.sector_tag` (`GET /screening` or lazy `GET /universe`), enforcing
  portfolio heat, sector, position-count, and drawdown-throttle caps after
  deterministic slot ranking.
- **Broker-equity sizing sync & saved-file mismatch protection (`#327`):**
  - `--ticker`, `--screening`, and `--screen-and-analyze` automatically sync
    live Alpaca Paper `equity` (converted to EUR using `--fx-usd-per-eur`,
    `GET /macro/latest`, or response FX fallback) and pass `account_size_eur`,
    `max_position_size_eur` (`account_size_eur * --max-position-pct`, default
    `0.25`), and optional `--risk-percentage` to Forseti `GET /screening` and
    `POST /analyze`. If broker credentials are unavailable (e.g.
    `--skip-broker-check`), a note records that Forseti default sizing was used.
  - Both `AnalyzeResponse` (when `decision == "trade"`) and
    `ScreeningResponse` surface `account_size_eur`. When using `--input-file`
    with an active broker check, payloads whose `account_size_eur` differs from
    live broker equity by more than `20%` emit a `sizing_basis_mismatch`
    warning in dry-run and refuse execution before submitting any broker order
    on `--execute` (override explicitly with `--allow-sizing-mismatch`). Legacy
    payloads omitting `account_size_eur` emit a `sizing_basis_unverified` /
    `sizing_basis_mismatch_suspected` warning without blocking execution.

## 4. Portfolio Risk Engine (`#310`)

`scripts/paper_trading` enforces deterministic portfolio-level risk controls by
default in CLI runs and `run_screen_and_trade`:

| Env Var | CLI Override | Default | Description |
| --- | --- | --- | --- |
| `PAPER_MAX_PORTFOLIO_HEAT_PCT` | `--max-heat-pct` | `0.06` | Max total open stop-risk (`total_heat_usd / equity`). Set `none` or `""` to disable. |
| `PAPER_MAX_POSITIONS_PER_SECTOR` | `--max-sector-positions` | `2` | Max active slots (open positions + open entry orders) per `SectorTag`. Set `none` or `""` to disable. |
| `PAPER_MAX_SECTOR_HEAT_PCT` | `--max-sector-heat-pct` | *(unset)* | Optional max portfolio heat ratio `(0, 1]` per sector. |
| `PAPER_MAX_OPEN_POSITIONS` | `--max-open-positions` | `6` | Max concurrent active portfolio slots. Set `none` or `""` to disable. |
| `PAPER_MAX_ANALYZE_CANDIDATES` | `--max-analyze-candidates` | `12` | Max Stage 1 `trade` candidates sent to Stage 2 `POST /analyze` (`#353`), preserving downgrade headroom above `PAPER_MAX_OPEN_POSITIONS=6`. Set `none` or `""` to disable. |
| `PAPER_SLOT_RANKING` | `--slot-ranking` | `risk_reward_x_confidence` | Candidate ranking mode (`risk_reward_x_confidence`, `confidence_desc`, `risk_reward_desc`, `ticker_asc`, `input_order`, `cross_sectional_rs`). |
| `PAPER_ENABLE_312_RANKING` | `--enable-312-ranking` / `--disable-312-ranking` | `true` | Validated via `#309` 68-ticker walk-forward ablation: enables Stage 1 cross-sectional RS `ranking_score` propagation into Stage 2 / slot ranking by default (`PAPER_ENABLE_312_RANKING=false` or `--disable-312-ranking` disables). |
| `PAPER_ENABLE_312_HAIRCUT` | `--enable-312-haircut` | `false` | `#309`-gated flag enabling graded Critic soft-penalty position-size haircuts (`max(0.25, 1 - 5 * penalty)`, whole-share floor; disabled by default). |
| `PAPER_DRAWDOWN_THROTTLE_PCT` | `--drawdown-throttle-pct` | `0.05` | Drawdown ratio `(0, 1)` from peak equity activating throttle. |
| `PAPER_DRAWDOWN_THROTTLE_USD` | `--drawdown-throttle-usd` | *(unset)* | Optional absolute drawdown USD (`> 0`) threshold. |
| `PAPER_DRAWDOWN_THROTTLE_MODE` | `--drawdown-throttle-mode` | `scale_risk` | `scale_risk` scales planned `qty` by `PAPER_DRAWDOWN_RISK_MULTIPLIER`; `halt` skips new entries. |
| `PAPER_DRAWDOWN_RISK_MULTIPLIER` | `--drawdown-risk-multiplier` | `0.5` | Whole-share multiplier `(0, 1]` under `scale_risk`. |
| `PAPER_UNBRACKETED_STOP_FALLBACK_PCT` | *(env)* | `0.15` | Conservative fallback risk fraction when an open position or entry order lacks a protective stop leg. |
| `PAPER_PHASE1_DRAWDOWN_CAP_EUR` | *(env)* | `1000.00` | Phase-1 risk benchmark forwarded to `strategy_config` and surfaced as `exceeds_phase1_cap` advisory. |
| `PAPER_EQUITY_HWM_USD` | `--peak-equity` | *(unset)* | Optional explicit peak equity USD baseline (recommended on stateless CI runners). |
| `PAPER_EQUITY_HWM_FILE` | `--hwm-file` | *(unset)* | Optional redacted JSON high-water-mark file (read-only in `--status`/dry-run; atomic `os.replace` on `--execute`). |

Pass `--no-portfolio-caps` to disable all caps and slot ranking for an ad-hoc run.

### Equity Sync & Saved-Payload Sizing Flags (`#327`)

| CLI Flag | Default | Description |
| --- | --- | --- |
| `--max-position-pct` | `0.25` | Cap `max_position_size_eur = round(account_size_eur * max_position_pct, 2)` when syncing live equity across `--ticker`, `--screening`, and `--screen-and-analyze`. |
| `--risk-percentage` | *(Forseti default `0.01`)* | Optional per-trade risk fraction override forwarded to `GET /screening` and `POST /analyze`. |
| `--fx-usd-per-eur` | *(auto via `/macro/latest`)* | Optional explicit EUR->USD FX rate override (USD per 1 EUR) used for live equity sync and `--input-file` mismatch checks. |
| `--allow-sizing-mismatch` | `false` | Allow `--input-file --execute` even when payload `account_size_eur` diverges from live broker equity by `> 20%`. |

### Cross-Sectional Ranking & Graded Critic Haircuts (`#312` / `#309` Gate)

Following `#309` 68-ticker 2x2 walk-forward ablation (`cross_sectional_rs` lifted Sharpe `0.6098 -> 1.3159`, net return `+5.97% -> +17.32%`, and lowered max drawdown `€895.04 -> €739.27`, whereas `soft_penalty_by_score` reduced return/Sharpe), `PAPER_ENABLE_312_RANKING` defaults to `true` while `PAPER_ENABLE_312_HAIRCUT` remains `false`:

- **Cross-sectional RS ranking (enabled by default; `--disable-312-ranking` or `PAPER_ENABLE_312_RANKING=false` opts out):** Propagates Stage 1 deterministic relative-strength `ranking_score` onto Stage 2 `TradeSignal`s and orders candidate slots by `cross_sectional_rs`.
- **Graded Critic size haircuts (`--enable-312-haircut`):** Scales whole-share `qty` via `floor(baseline_qty * max(0.25, 1 - 5.0 * penalty))` on soft Critic penalties (`verdict` in `{"accept", "pass"}`, `0 < penalty <= 0.10`, `decision_changed=false`), skipping with `critic_haircut_below_min_size` when `< 1` share, while preserving 100% hard blocks (`revise`/`reject`/`downgrade`, `violated_hard_rule`, `stale_or_incomplete_data`, `analyst_contradiction`) and leaving `AnalyzeResponse` deterministic risk fields untouched.

### Pre-Stage-2 Filtering, Stage 1 Top-K Cap, & Slot Ranking (`#353` / `#310`)

Before Stage 2 `POST /analyze` runs in `run_screen_and_trade` (`--screen-and-analyze`),
Forseti bounds LLM fan-out deterministically without mutating broker state or HWM files:

1. **Pre-Stage-2 deterministic eligibility filtering (in original Stage 1 order):**
   When broker state is available, Stage 1 `trade` candidates that cannot be
   admitted regardless of Stage 2 LLM output are skipped before `POST /analyze`
   with machine-readable reasons:
   - `drawdown_throttle_pre_analyze`: Active drawdown throttle in `halt` mode.
   - `duplicate_symbol_pre_analyze`: Symbol already has an open position, open
     order, or earlier entry in the Stage 1 batch (unless `--allow-duplicate`).
   - `max_open_positions_pre_analyze`: Portfolio is already at
     `PAPER_MAX_OPEN_POSITIONS` (e.g., `6/6` slots occupied -> `0` LLM calls).
   - `sector_cap_pre_analyze`: Candidate's sector is already at
     `PAPER_MAX_POSITIONS_PER_SECTOR` (when `0/2` or `1/2`, candidates stay
     eligible so Stage 2 downgrades can roll into runner-ups).
2. **Deterministic Stage 1 `slot_ranking` top-K cap:**
   Eligible Stage 1 `trade` candidates are ranked deterministically using Stage 1
   fields matching the active `PAPER_SLOT_RANKING` mode (`risk_reward_x_confidence`
   by default, or `cross_sectional_rs` when `#312` ranking is enabled) and capped
   at `PAPER_MAX_ANALYZE_CANDIDATES` / `--max-analyze-candidates` (default `12`,
   preserving downgrade headroom above `max_open_positions=6`; set `none` or `""`
   to opt out). Candidates ranked `K+1..N` are skipped with `analyze_cap_reached`.
3. **Transparent reporting:**
   Both JSON output (`AutoRunReport.to_dict()`) and Markdown summaries
   (`render_auto_markdown` / `$GITHUB_STEP_SUMMARY`) expose
   `stage2_analyzed_count`, `stage2_skipped_pre_analyze_count`,
   `max_analyze_candidates`, and per-ticker `pre_analyze_skips` (scrubbed by
   `redact_public_text` / `sanitize_snapshot_payload`).

Then, for Stage 2 `trade` outputs entering `execute_signals`:

1. Pre-slot checks (`build_order_plan`, Critic gate, broker/batch duplicate checks) run first in original input order.
2. Remaining `trade` candidates are ranked deterministically (`ranking_score` when supplied, else `risk_reward * confidence`, tie-broken by `-risk_reward`, `-confidence`, `ticker` ascending).
3. Each ranked slot is evaluated against:
   - Drawdown throttle (`drawdown_throttle_active`)
   - Concurrent slot cap (`max_open_positions_reached`)
   - Per-sector count & heat caps (`sector_cap_reached`)
   - Total portfolio stop-risk heat cap (`portfolio_heat_cap_reached`)
   - Remaining buying power (`insufficient_buying_power`)

## 5. Usage (Docker Compose)

Preview (dry-run) from a running local API (`make up`):

```bash
# Single ticker or comma-separated tickers via POST /analyze
make paper-trade ticker=NVDA
make paper-trade ticker=NVDA,LMT

# Whole universe via GET /screening
make paper-trade screening=1

# From a saved Forseti JSON response (AnalyzeResponse or ScreeningResponse)
make paper-trade file=path/to/analyze-response.json

# Structured JSON output
make paper-trade ticker=NVDA json=1
```

Submit orders to Alpaca Paper Trading:

```bash
make paper-trade ticker=NVDA execute=1
make paper-trade screening=1 execute=1
make paper-trade file=path/to/analyze-response.json execute=1
```

Target Cloud Run via `make cloud-proxy` (running on host port `8080`):

```bash
make paper-trade ticker=NVDA url=http://host.docker.internal:8080
```

Inspect Alpaca Paper account balance, open positions, and open orders:

```bash
make paper-status
make paper-status json=1
```

## 6. Automated Two-Stage Screening & GitHub Actions Schedule

To run the full two-stage loop (`GET /screening?verbose=true` ->
`POST /analyze?include_trace=true` on deterministic `trade` candidates ->
Critic-gated Alpaca Paper execution -> post-run account status) locally against
`make cloud-proxy`:

```bash
# Dry-run preview (default; caps Stage 2 /analyze to top 12 ranked candidates)
make paper-screen-trade url=http://host.docker.internal:8080

# Override or disable the Stage 2 candidate cap for an ad-hoc run
make paper-screen-trade url=http://host.docker.internal:8080 max_analyze_candidates=16
make paper-screen-trade url=http://host.docker.internal:8080 max_analyze_candidates=none

# Auto-submit clean trades (skips trades where Critic applied a penalty/revision)
make paper-screen-trade url=http://host.docker.internal:8080 execute=1

# Override the Critic pause gate explicitly
make paper-screen-trade url=http://host.docker.internal:8080 execute=1 allow_critic_penalty=1
```

### Scheduled GitHub Actions Job (`ops.yml` -> `paper_trade`)

`.github/workflows/ops.yml` includes a `paper_trade` job that authenticates
as the `forseti-ops` (`GCP_OPS_SA`) WIF identity (`roles/run.invoker` on
`forseti-api`, `roles/run.viewer`):

- **Schedule:** `15 0 * * 2-6` UTC (`19:15 EST` / `20:15 EDT` Mon–Fri, right
  after the `18:30 America/New_York` `forseti-daily-refresh` job) with
  `--trading-days-only` so US market holidays are skipped at zero LLM cost.
- **Critic gate:** On schedule, `--execute` submits bracket orders when the
  final `POST /analyze` decision is `trade` and Critic did not reject, revise,
  or downgrade the decision (`verdict` not in `{"revise", "reject", "downgrade"}`,
  `decision_changed == false`, `proposed_decision` is `null` or `"trade"`), and
  any deterministic confidence penalty is a soft trim (`applied_confidence_penalty <= 0.10`
  with `verdict="accept"`, such as `-0.05` polarity-clash trims). Real revisions,
  rejections, downgrades, or high-severity penalties (`> 0.10`) pause and are
  logged in the workflow Job Summary (`critic_penalty_requires_review`) with
  their planned levels.
- **Manual dispatch:** In **Actions -> Ops -> Run workflow**, set
  `run_paper_trade=true` (dry-run by default; optionally set
  `paper_trade_execute=true` and/or `allow_critic_penalty=true`).
- **One-time GitHub setup:** Add two **Repository Secrets** (not Environment
  secrets, because `forseti-ops`'s WIF binding uses no environment) under
  **Settings -> Secrets and variables -> Actions**:
  - `ALPACA_PAPER_API_KEY`
  - `ALPACA_PAPER_API_SECRET`

