# Before calling the work done

- run the tests locally
- `make up` and try to execute the newly introduced endpoint
- make sure there are tests for the new code introduced, and the relevant tests are adjusted
- the pipeline is green, meaning all the checks have passed and the project builds fine
- **check the actual GitHub Actions workflow runs for the PR's head commit, not just the PR checks summary.** A PR check can show green while the underlying Actions run is still queued, cancelled, or failed for an unrelated reason (flaky job, infra hiccup). Open the PR's **Checks**/**Actions** tab (or use `actions_list`/`get_job_logs`), confirm every required workflow run is `completed`/`success` for the latest commit, and read the job logs when anything is red, yellow, or missing.
- **after merging, check the GitHub Actions runs for the merge commit and confirm every job completed successfully.** If any job is unsuccessful, immediately revert the merge and return to the latest green state; do not fix forward.
- if there are any problems -- read the logs, find a mistake, re-do the check

**Remote mode.** When the author has no local Docker environment, the requirement to run `make up` and call the endpoint is satisfied by a green `Smoke` workflow run whose run URL and artifact are linked in the PR body. Every other item in this document applies unchanged.

## After an epic is merged and deployed

Once an epic PR is merged to `main` and all post-merge `main` pipelines (`Build-n-test`, `Sync Wiki` if docs changed, `Deploy`, and the automatic Cloud Scorecard (`cloud-scorecard.yml`)) complete `success`, run the full cost-confirmed live verification pass against the deployed revision before considering the epic closed out:

1. **Cloud Release Eval (`component` + `system` judges):** Post `/release-eval` (exact comment body, owner account) on the epic issue (or dispatch `release-eval.yml` on `main` with `confirm_cost=yes`, `suite=all`) and verify `Deterministic gates`, `Component & calibration judges`, `System judges (Cloud Run Job forseti-release-eval)`, and `Aggregate & publish release report` all pass with zero regressions.
2. **Cloud Release Eval (`calibration` suite):** Dispatch `gh workflow run release-eval.yml --ref main -f confirm_cost=yes -f suite=calibration` and verify `bad_claim_recall`, `cohens_kappa`, and the release report gate pass.
3. **Cloud Trust & Live Demo (`/verify full`):** Post `/verify full` (exact comment body) on `#121` and confirm `exit.cloud-trust` (`0` invariant violations, `0` unparsable synthesis), `exit.demo` (`3/3` persisted traced runs), and `gcp5.universe-coverage` pass on the newly deployed Cloud Run revision.
4. **Live Paper-Trade Dry-Run (`Ops`):** When the epic touches trading, risk, sizing, portfolio logic, screening, or API endpoints, dispatch `gh workflow run ops.yml --ref main -f run_paper_trade=true -f paper_trade_execute=false` and verify the live redacted summary (lifecycle, screening, enforced agentic analysis, portfolio risk snapshot, and attribution) succeeds with zero orders submitted.
5. **Local Docker Compose live model evals (when GCP ADC is available):** Run the cost-confirmed Vertex AI / Gemini suites against the merged `main` commit inside Docker Compose:
   - `make eval-fundamental-agent-live CONFIRM_COST=yes`
   - `make eval-critic-live CONFIRM_COST=yes`
   - `make eval-technical-agent-live CONFIRM_COST=yes`
   - `make eval-synthesizer-live CONFIRM_COST=1`
6. **Evidence-backed issue closure:** Tick the epic's Validation checkboxes only with links to verified evidence (PR, CI runs, Cloud Scorecard, and Release Eval report).
