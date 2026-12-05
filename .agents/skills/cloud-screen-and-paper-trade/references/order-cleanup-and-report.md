# Order Cleanup Script & Report Structure

Reference helpers for the `cloud-screen-and-paper-trade` skill.

## Optional: Symbol Order Cleanup

Use **only** when the user explicitly requests canceling open Alpaca Paper
orders for specific ticker(s). Do **not** modify repository files — write the
helper to the conversation scratch directory and mount it read-only into the
Docker Compose `app` container so it reuses Forseti's paper-only URL validator
(`validate_paper_base_url`) and credential redaction (`AlpacaCredentials`).

### Scratch Script (`<scratch>/cancel_paper_orders.py`)

```python
from __future__ import annotations

import os
import sys
import httpx

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from scripts.paper_trading.alpaca_client import (
    ALPACA_PAPER_BASE_URL,
    AlpacaCredentials,
    validate_paper_base_url,
)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: cancel_paper_orders.py SYMBOL [SYMBOL ...]", file=sys.stderr)
        return 2
    targets = {arg.strip().upper() for arg in sys.argv[1:] if arg.strip()}

    creds = AlpacaCredentials(
        api_key=os.environ.get("ALPACA_PAPER_API_KEY", ""),
        api_secret=os.environ.get("ALPACA_PAPER_API_SECRET", ""),
    )
    base_url = validate_paper_base_url(
        os.environ.get("ALPACA_PAPER_BASE_URL") or ALPACA_PAPER_BASE_URL
    )
    with httpx.Client(
        base_url=base_url,
        headers=creds.auth_headers(),
        timeout=30.0,
    ) as client:
        resp = client.get(
            "/v2/orders",
            params={
                "status": "open",
                "symbols": ",".join(sorted(targets)),
                "nested": "false",
            },
        )
        resp.raise_for_status()
        orders = [
            o for o in resp.json() if str(o.get("symbol", "")).upper() in targets
        ]
        if not orders:
            print(f"No open orders found for {sorted(targets)}.")
            return 0
        print(f"Found {len(orders)} open order(s) for {sorted(targets)}:")
        for o in orders:
            print(
                f"  id={o['id']} symbol={o['symbol']} side={o['side']} "
                f"type={o['type']} qty={o.get('qty')} limit={o.get('limit_price')} "
                f"stop={o.get('stop_price')} status={o.get('status')} "
                f"client_order_id={o.get('client_order_id')}"
            )
        for o in orders:
            # Skip child legs held by an active parent bracket order;
            # deleting the parent automatically cancels its held legs.
            if o.get("status") == "held":
                continue
            del_resp = client.delete(f"/v2/orders/{o['id']}")
            print(f"DELETE /v2/orders/{o['id']} -> HTTP {del_resp.status_code}")
            if del_resp.status_code not in (200, 204):
                print(del_resp.text, file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### Invocation (Docker Compose)

```bash
zsh -ic 'export ALPACA_PAPER_API_KEY ALPACA_PAPER_API_SECRET ALPACA_PAPER_BASE_URL && \
  docker compose run --rm --no-deps --env-from-file .env \
    -e ALPACA_PAPER_API_KEY -e ALPACA_PAPER_API_SECRET -e ALPACA_PAPER_BASE_URL \
    -v "$PWD/scripts:/app/scripts:ro" \
    -v "<scratch>/cancel_paper_orders.py:/tmp/cancel_paper_orders.py:ro" \
    app python /tmp/cancel_paper_orders.py NVDA'
```

Always follow cleanup with `make paper-status` to confirm zero target orders
remain and all other positions/orders are untouched.

---

## Final Report Structure

Keep the user-facing response concise, redacted, and grounded verbatim in API
outputs:

```markdown
### 1. Cloud Universe Screening (`GET /screening?verbose=true`)
- **Service:** `forseti-api` (`forseti-505116`, `europe-west4`, revision `<rev>`)
- **Generated:** `<generated_at>` (`<engine_version>`)
- **Summary:** `<total>` active — **`<trade>` `trade`**, `<watchlist>` `watchlist`, `<no_trade>` `no_trade`, `<errors>` errors
- **`trade` candidates:** `<tickers>`
- **Notable `watchlist` runners-up:** `<tickers with checklist >= 8 downgraded on R:R>`

### 2. Full Agentic Analysis (`POST /analyze?include_trace=true`)
For each `trade` candidate (`trace_id`: `<id>`, cost: `$<usd>`):
- Verbatim fields: `decision`, `entry_range`, `stop_loss`, `take_profit`, `risk_reward`, `position_size_eur`, `confidence`, `time_stop_at`, `warnings`
- Specialist & Critic summary: Fundamental signal/adj, Technical signal/trend/adj, Synthesizer fallback status, Critic verdict/penalty/objections
- **Execution gate verdict:** Auto-executed (no Critic penalty) OR Paused for confirmation (Critic penalty/revision)

### 3. Alpaca Paper Order & Account Status (`make paper-trade` / `make paper-status`)
- Dry-run / submitted order details (`order_id`, `client_order_id`, qty, limit, SL, TP1, reference TP2, `time_stop_at`)
- Confirmed `make paper-status` snapshot (account status, equity/cash/buying power, open positions, open orders)
- (If requested) Canceled symbol orders and post-cleanup confirmation

*Tests were not run because no code changed.*
```
