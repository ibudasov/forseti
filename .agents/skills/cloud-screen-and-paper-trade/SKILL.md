---
name: cloud-screen-and-paper-trade
description: >-
  Use this skill when the user asks to screen the deployed cloud Forseti API
  (forseti-api in forseti-505116), run full enforced agentic analysis on trade
  candidates, preview or submit Alpaca Paper Trading bracket orders via existing
  Makefile targets (make paper-status / make paper-trade), or clean up open
  Alpaca Paper test orders for a specific symbol.
---

# Cloud Screen & Alpaca Paper Trade Runbook

Run Forseti's end-to-end cloud screening, enforced agentic analysis, and
Alpaca Paper Trading execution loop with strict paper-only, redaction, and
Critic-gated submission rules.

For the optional symbol order-cleanup script and final report template, see
[order-cleanup-and-report.md](./references/order-cleanup-and-report.md).

## Guardrails (Non-Negotiable)

1. **Paper-only broker boundary**: Only interact with Alpaca Paper Trading
   (`https://paper-api.alpaca.markets`) via `scripts/paper_trading`. Never touch
   live brokerage endpoints or manual accounts (e.g. DEGIRO), and never ask for
   credentials.
2. **Cloud read-only & redaction rules (`AGENTS.md`, `docs/gcp-access.md`)**:
   - Reuse an existing owner-authorized `gcloud` session only. Never run
     `gcloud auth login`, modify cloud resources/IAM/secrets/auth, or run
     `terraform apply`.
   - Never print API keys, secrets, ID tokens, raw private logs, owner emails,
     or private Cloud Run URLs (`*.a.run.app`).
3. **Docker Compose only**: Run all Forseti paper-trading and Python commands
   through existing `Makefile` targets / Docker Compose (`app` service), never
   bare host Python.
4. **Verbatim numbers**: Quote `decision` and all risk/confidence fields
   (`entry_range`, `stop_loss`, `take_profit`, `risk_reward`,
   `position_size_eur`, `confidence`, `time_stop_at`, `trace_id`) verbatim from
   the API without rounding, recalculating, or reordering.

---

## Stage 0: Pre-Flight Checks

1. **Cloud scorecard (`ibudasov/forseti#121`)**:
   Read the `<!-- forseti-scorecard -->` comment on `#121` and note the scored
   commit SHA, `gcp4.runtime`, `gcp5.freshness`, and `gcp5.universe-coverage`
   (`trade-passed=...`, `macro=...`).
2. **Worktree check**:
   Verify `Makefile` contains `paper-trade` and `paper-status`. If this
   worktree is behind `origin/main` and clean (`git status --short`), fast-forward
   with `git fetch origin main && git merge --ff-only FETCH_HEAD`.
3. **Active `gcloud` session**:
   Run `gcloud auth list` to confirm an owner-authorized session exists. If none
   exists, stop and report the block without starting login.
4. **Alpaca Paper credentials presence (never print values)**:
   Check `.env` key names and interactive `zsh` (`~/.zshrc`) for
   `ALPACA_PAPER_API_KEY`, `ALPACA_PAPER_API_SECRET`, and
   `ALPACA_PAPER_BASE_URL` using `SET`/`UNSET` only:
   ```bash
   zsh -ic 'for v in ALPACA_PAPER_API_KEY ALPACA_PAPER_API_SECRET ALPACA_PAPER_BASE_URL; do if [ -n "${(P)v}" ]; then echo "$v=SET"; else echo "$v=UNSET"; fi; done'
   ```
   - Also check whether they are **exported** to child processes (e.g.,
     `python3 -c 'import os; print([k for k in sorted(os.environ) if "ALPACA" in k])'`
     inside `zsh -ic`).
   - If variables are shell-local in `~/.zshrc` (not `export`ed), prefix `make`
     invocations with `zsh -ic 'export ALPACA_PAPER_API_KEY ALPACA_PAPER_API_SECRET ALPACA_PAPER_BASE_URL && ...'`
     and remind the user in the final summary to add `export` in `~/.zshrc` (or
     move them to `.env`).

---

## Stage 1: Cloud Universe Screening (`GET /screening?verbose=true`)

1. **Fetch live Alpaca Paper equity & FX first** (or run `make paper-trade` /
   `make paper-screen-trade` directly, which syncs equity automatically):
   ```bash
   make paper-status json=1
   ```
   Extract `account.equity` (USD).
2. **Start authenticating Cloud Run proxy** on a free local port (avoid `8080`
   if already in use; e.g. `18080`) as a background daemon:
   ```bash
   gcloud run services proxy forseti-api --region europe-west4 --project forseti-505116 --port 18080
   ```
   Do not echo the `*.a.run.app` target URL in any summary.
3. **Fetch `/macro/latest` for FX** and compute synced sizing parameters so
   screening and analysis never fall back to Forseti's `€10,000` default:
   ```bash
   curl --silent --show-error --fail --max-time 30 \
     -o "<scratch>/macro.json" \
     'http://127.0.0.1:18080/macro/latest'
   ```
   Compute `account_size_eur = round(equity_usd / eur_usd, 2)` and
   `max_position_size_eur = round(account_size_eur * 0.25, 2)`.
4. **Run deterministic universe screening** (quote the URL in `zsh` so `?` is
   not globbed; save output to conversation scratch directory):
   ```bash
   curl --silent --show-error --fail --max-time 120 --create-dirs \
     -o "<scratch>/screening.json" \
     "http://127.0.0.1:18080/screening?verbose=true&account_size_eur=${ACCOUNT_SIZE_EUR}&max_position_size_eur=${MAX_POSITION_SIZE_EUR}"
   ```
5. **Parse `<scratch>/screening.json`**:
   - Record `generated_at`, `engine_version`, and `summary`
     (`total`, `trade`, `watchlist`, `no_trade`, `errors`).
   - Collect all tickers with `status == "ok"` and `decision == "trade"`.
   - Note high-scoring `watchlist` runners-up (e.g., `checklist_score >= 8`
     downgraded only on `risk_reward < 1.50`).
   - If `trade == 0`, stop the Cloud Run proxy daemon and report the screening
     summary (skip Stages 2–4).

---

## Stage 2: Full Enforced Agentic Analysis (`POST /analyze?include_trace=true`)

`/screening` is deterministic-only (`v1.rules.1`) and skips specialists and the
Critic. Always run full agentic analysis on every `trade` candidate before
considering any paper order.

1. For each `trade` ticker `<SYMBOL>`, call the cloud API through the proxy with
   the synced `account_size_eur` and `max_position_size_eur` (or use
   `make paper-trade ticker=<SYMBOL> url=http://host.docker.internal:18080` /
   `make paper-screen-trade`), and save the exact JSON response to
   `<scratch>/analyze_<symbol>.json`:
   ```bash
   curl --silent --show-error --fail --max-time 300 \
     -X POST -H 'content-type: application/json' \
     -d "{\"ticker\":\"<SYMBOL>\",\"account_size_eur\":${ACCOUNT_SIZE_EUR},\"max_position_size_eur\":${MAX_POSITION_SIZE_EUR}}" \
     -o "<scratch>/analyze_<symbol>.json" \
     'http://127.0.0.1:18080/analyze?include_trace=true'
   ```
   Saving the JSON lets `make paper-trade file=...` reuse the exact cloud
   verdict and `trace_id` (as deterministic `client_order_id`) without an extra
   Vertex AI call or keeping the proxy open, and satisfies `--input-file`
   sizing-basis verification against your Alpaca Paper equity.
2. **Stop the Cloud Run proxy daemon immediately** after all `/analyze` calls
   finish, and verify no background tasks remain running.
3. For each analyzed ticker, inspect:
   - Verbatim decision and risk fields: `decision`, `entry_range`, `stop_loss`,
     `take_profit` (note `take_profit[0]` is TP1 via `TP1_POLICY=r_multiple`,
     `1.5R` default per `app/settings.py` & `app/services/risk.py`, and
     `take_profit[1]` is TP2 = `2.0R`), `risk_reward`, `position_size_eur`,
     `account_size_eur`, `shares`, `position_size_usd`, `fx_usd_per_eur`,
     `confidence`, `time_stop_at`, `warnings`, `trace_id`.
   - Agentic effects & trace metadata: `fundamental_agent_effect`,
     `technical_agent_effect`, `synthesizer_effect`, `critic_effect` (`verdict`,
     `applied_confidence_penalty`, `proposed_decision`, `decision_changed`,
     `objection_counts`, `deterministic_objection_ids`), and
     `trace.estimated_cost_usd`.

---

## Stage 3: Paper Account Status & Dry-Run Preview

1. **Check Alpaca Paper account status** (inside Docker Compose):
   ```bash
   make paper-status
   ```
   (Use the `zsh -ic 'export ALPACA_PAPER_API_KEY ALPACA_PAPER_API_SECRET ALPACA_PAPER_BASE_URL && ...'`
   wrapper if credentials were shell-local.) Confirm account status is `ACTIVE`,
   note equity/cash/buying power, and inspect existing open positions and orders.
2. **Dry-run every ticker whose final `/analyze` verdict is `trade`**:
   ```bash
   make paper-trade file="<scratch>/analyze_<symbol>.json"
   ```
   Verify the output shows `ready_to_submit`, paper-only broker check passed,
   valid bracket geometry (`stop_loss < entry_high < take_profit[0]`),
   whole-share `qty >= 1`, and no duplicate open position/order.

---

## Stage 4: Critic-Gated Execution (`execute=1`) & Verification

Evaluate the submission gate independently for each surviving `trade` ticker:

- **Auto-submit (`execute=1`) ONLY if ALL of the following hold:**
  1. Final `POST /analyze` `decision == "trade"`.
  2. **No Critic penalty or revision**: `critic_effect` is absent, OR all of:
     - `applied_confidence_penalty` is `0` or `None`
     - `decision_changed` is `false`
     - `verdict` is not `"revise"`, `"reject"`, or `"downgrade"`
     - `proposed_decision` is `"trade"` or `None`
  3. Dry-run succeeded cleanly with `ready_to_submit` and zero duplicate
     conflicts.
- **Otherwise PAUSE before `execute=1` and ask the user for confirmation:**
  - Trigger a pause if the Critic applied **any** confidence penalty
    (`applied_confidence_penalty > 0`), issued `verdict == "revise"`, proposed a
    downgrade (`proposed_decision != "trade"`), or if dry-run reported a
    duplicate/error.
  - Show the verbatim trade parameters, dry-run bracket preview, specialist
    signals, and Critic objections, and wait for explicit approval before
    submitting.

When authorized (auto-gate passed or user confirmed):

1. **Submit the bracket order**:
   ```bash
   make paper-trade file="<scratch>/analyze_<symbol>.json" execute=1
   ```
2. **Re-verify live account state**:
   ```bash
   make paper-status
   ```
   Confirm the submitted order (or immediate fill if during US market hours),
   attached bracket legs (TP1 active limit sell + Alpaca-held SL leg), and
   updated equity/cash/buying power.

---

## Stage 5 (Optional): Clean Up Test / Stale Paper Orders by Symbol

Run **only** when the user explicitly asks to cancel open Alpaca Paper orders
for specific ticker(s) (e.g., old `NVDA` test orders).

1. Follow the Docker Compose scratch-script procedure in
   [order-cleanup-and-report.md](./references/order-cleanup-and-report.md#optional-symbol-order-cleanup).
2. Filter strictly to `symbol == "<TARGET>"`, never cancel `held` bracket legs
   directly (canceling the parent cancels its held legs), and never touch other
   symbols' orders or positions.
3. Re-run `make paper-status` to confirm `0` open orders remain for the target
   symbol and all other positions/orders are intact.

---

## Final Summary Checklist

Use the report format in
[order-cleanup-and-report.md](./references/order-cleanup-and-report.md#final-report-structure):
- Screening totals, `trade` hits, and notable `watchlist` runners-up.
- Verbatim `POST /analyze` fields, specialist/Critic effects, and whether the
  auto-execute gate passed or paused.
- Confirmed `make paper-status` output (and any canceled test orders).
- Redaction check (no private Cloud Run URLs, emails, or secret values).
- Explicit note on tests (e.g., *"Tests were not run because no code changed."*).
