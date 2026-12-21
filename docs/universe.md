# Supported Universe & Sectors

Forseti tracks a curated universe of **68 US-listed equities** (`USD`, `NASDAQ`/`NYSE`) defined in `app/ingestion/universe.py` and seeded idempotently into the `security` table via `seed_universe()`.

## Target Sectors (13)

`SectorTag` in `app/db/models.py` enforces thirteen singular sector tags via the `ck_security_sector_tag` database constraint:

| `SectorTag` | Focus | Seeded count |
| --- | --- | --- |
| `ai` | AI semiconductors, general hyperscalers, and AI software platforms | 5 |
| `neocloud` | Pure-play GPU clouds and dedicated AI/HPC cloud infrastructure pivots | 8 |
| `defence` | Aerospace, defence primes, and autonomous defence systems | 5 |
| `nuclear` | Nuclear generation, SMR developers, and nuclear engineering | 5 |
| `green_energy` | Clean power, solar, fuel cells, and energy storage | 5 |
| `quantum` | Quantum hardware and quantum computing platforms | 5 |
| `robotics` | Surgical, industrial, warehouse, and autonomous robotics | 5 |
| `space` | Launch providers, lunar/orbital infrastructure, and space telecom/imagery | 5 |
| `healthcare` | Pharmaceuticals, managed care, life-science tools, and biotechnology | 5 |
| `financials` | Money-center banks, payment networks, asset managers, and insurance | 5 |
| `industrials` | Heavy machinery, industrial automation, freight rail, and equipment rental | 5 |
| `energy` | Integrated oil & gas, upstream exploration & production, and refining | 5 |
| `consumer_staples` | Warehouse retail, household & personal products, and beverages | 5 |

## Non-Thematic Sector Diversification (#329)

To reduce single-factor correlation across high-beta thematic growth names, Forseti adds five uncorrelated non-thematic sectors (`healthcare`, `financials`, `industrials`, `energy`, `consumer_staples`) with 25 liquid US-incorporated equities (`USD`, `NASDAQ`/`NYSE`, domestic `10-K` / `10-Q` SEC filers reporting under `us-gaap`).

### Inclusion Rationale

- **High liquidity & primary US regulatory coverage**: Every addition is a widely traded large-cap domestic issuer filing Form `10-K`/`10-Q` with SEC EDGAR, ensuring reliable OHLCV history, fundamentals, and RAG filing extraction without changing ingestion timeouts or pipeline topology.
- **Sector-news proxy coverage**: `SectorNewsIngestor.SECTOR_PROXY_TICKERS` maps each new sector to a liquid sector benchmark (`LLY`, `JPM`, `CAT`, `XOM`, `COST`).
- **Existing universe immutability**: All 43 pre-existing entries keep their exact ticker, name, exchange, and `sector_tag`.

| Sector | Tickers (5 each) |
| --- | --- |
| `healthcare` | `LLY`, `UNH`, `ABBV`, `TMO`, `VRTX` |
| `financials` | `JPM`, `V`, `GS`, `BLK`, `PGR` |
| `industrials` | `CAT`, `HON`, `DE`, `UNP`, `URI` |
| `energy` | `XOM`, `CVX`, `COP`, `EOG`, `MPC` |
| `consumer_staples` | `COST`, `PG`, `KO`, `PEP`, `CL` |

## Neocloud Inclusion & Overlap Rules

### Repeatable Inclusion Rule

A company qualifies for `SectorTag.neocloud` (`"neocloud"`) when it satisfies all of the following:

1. **Listing & currency**: Publicly traded on a major US exchange (`NASDAQ` or `NYSE`) and quoted in `USD`.
2. **Core business**: Operates as a pure-play GPU/AI cloud provider or a dedicated AI/HPC cloud infrastructure and colocation pivot whose primary revenue or primary growth and capex thesis is specialized AI/GPU compute or purpose-built AI/HPC hosting.
3. **Verifiable regulatory reporting**: Files structured financials and narrative disclosures with the SEC (Form `10-K`/`10-Q` for domestic issuers, or Form `20-F`/`20-F/A` and `6-K` under `us-gaap` for Foreign Private Issuers).

### Deterministic Overlap Rule (`neocloud` vs. `ai`) & Exclusions

- **Precedence**: If a candidate qualifies as both `ai` and `neocloud`, **`neocloud` takes deterministic precedence** whenever its primary revenue or primary growth/capex thesis is specialized AI/GPU cloud compute or purpose-built AI/HPC hosting.
- **General hyperscalers excluded from `neocloud`**: Multi-product cloud hyperscalers (`MSFT`, `GOOGL`, `AMZN`, `ORCL`) remain outside `neocloud` (e.g., `MSFT` and `GOOGL` remain `ai`).
- **Silicon, server, and power-cooling vendors excluded from `neocloud`**: Chipmakers, OEM server assemblers, and thermal/electrical equipment vendors (`NVDA`, `AMD`, `SMCI`, `VRT`) are excluded from `neocloud` (e.g., `NVDA` and `AMD` remain `ai`).
- **Existing universe immutability**: Adding `neocloud` does not re-tag any of the 35 pre-existing seeded tickers.

## Initial Curated Neocloud Basket (8 Tickers)

All eight `neocloud` entries are `NASDAQ`-listed in `USD`:

| Ticker | Company Name | Exchange / Currency | SEC Forms | Business Rationale |
| --- | --- | --- | --- | --- |
| `CRWV` | CoreWeave, Inc. | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Flagship pure-play AI/GPU cloud infrastructure provider; also serves as `SectorNewsIngestor` proxy for `"neocloud"`. |
| `NBIS` | Nebius Group N.V. | `NASDAQ` / `USD` | `20-F` / `20-F/A`, `6-K` (`us-gaap`) | Dutch Foreign Private Issuer operating a full-stack AI GPU cloud platform, reporting under U.S. GAAP. |
| `WYFI` | WhiteFiber, Inc. | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Pure-play GPU cloud and purpose-built HPC data-center infrastructure operator. |
| `IREN` | IREN Limited | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Vertically integrated AI cloud (GPUaaS) and power-backed AI/HPC data-center operator. |
| `APLD` | Applied Digital Corporation | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Purpose-built AI/HPC data centers and GPU cloud hosting infrastructure. |
| `CORZ` | Core Scientific, Inc. | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Large-scale AI/HPC hosting and colocation infrastructure provider (independent post-Oct 2025). |
| `WULF` | TeraWulf Inc. | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Zero-carbon powered AI/HPC data-center hosting infrastructure. |
| `CIFR` | Cipher Digital Inc. | `NASDAQ` / `USD` | `10-K` / `10-Q`, `8-K` | Formerly Cipher Mining Inc.; transitioning power-advantaged sites into HPC/AI data-center hosting. |

## Sector-Agnostic Risk-First Guarantee

Forseti keeps its entire analytical and risk pipeline **100% sector-agnostic**:

- **Zero sector-specific overrides**: `app/services/analyzer.py`, `app/services/vetoes.py`, `app/services/checklist.py`, `app/services/risk.py`, `app/services/fundamental_context.py` (`EVIDENCE_QUESTIONS`), specialist analysts, `DecisionSynthesizer`, Critic/Guardrail, and conversational prompts contain no sector-specific exemptions or thresholds across any of the 13 `SectorTag` values.
- **Identical conservative behavior**: Missing price bars, missing or stale fundamentals, RSI/VIX vetoes, and failing checklist items produce the standard warnings, `watchlist`, or `no_trade` decisions identically for `neocloud`, the 5 diversified non-thematic sectors, and all other sectors.

## Review Cadence & `is_active` Preservation Policy

- **Quarterly review cadence**: The curated universe is reviewed quarterly against the inclusion rule, deterministic overlap rule, exchange listing status, and SEC filing cadence (including any FPI transitions between `20-F` and `10-K`).
- **Idempotent seeding & `is_active` preservation**: Running `seed_universe()` inserts missing entries with `currency="USD"` and `is_active=True`, updates `name`, `exchange`, or `sector_tag` if metadata drifts, and **preserves `is_active=False`** if an operator has deactivated a security.
- **Survivorship caveat**: Active universe seeding reflects currently listed securities and excludes historically delisted, acquired, or bankrupt equities (`app.ingestion.universe.SURVIVORSHIP_CAVEAT`).
