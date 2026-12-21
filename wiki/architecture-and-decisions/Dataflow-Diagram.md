# Dataflow Diagram

Level 1 data flow diagram (DFD) of the trading decision-support system from the original design.

> **Note:** This is the original design. LangGraph orchestration and the Streamlit UI were later replaced by the ADK `SequentialAgent` spine behind the private `forseti-api` Cloud Run service. See [System Architecture](System-Architecture) and [Cloud Infrastructure Diagram](Cloud-Infrastructure-Diagram) for the current design.

```mermaid
%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%
flowchart TB
    USER(["<b>User / Investor</b><br/>External entity"])
    P1("<b>1.0 Input Normalization</b><br/>Validates format · resolves platform links to US ticker")
    D1[("<b>D1 · Active Analysis Target</b><br/>Current context (in-memory / state)")]

    subgraph STRUCT["Structured Track"]
        direction TB
        P2("<b>2.0 Structured Data Ingestion</b><br/>yfinance · Alpha Vantage · VIX")
        D2[("<b>D2 · PostgreSQL Feature Store</b><br/>OHLCV · RSI · SMA 50/200 · volume<br/>Debt/Equity · growth · FCF")]
        P3("<b>3.0 Deterministic Rules Engine</b><br/>Risk budget · checklist · hard vetoes · entry/exit math")
        P2 -->|"Raw price & ratios"| D2
        D2 -->|"Features & technicals"| P3
    end

    subgraph RAGTRACK["Unstructured RAG Track"]
        direction TB
        P4("<b>4.0 Document Ingestion & Chunking</b><br/>10-K risk sections · transcripts · news")
        D3[("<b>D3 · Cloud Storage & Vector DB</b><br/>Raw PDFs in GCS · pgvector / Vertex Search")]
        P5("<b>5.0 RAG Explanation Synthesis</b><br/>Bull / bear summaries · catalyst checks (Gemini)")
        P4 -->|"Document chunks"| D3
        D3 -->|"Retrieved passages"| P5
    end

    P6("<b>6.0 LangGraph Fusion & Critic Check</b><br/>Fuses risk metrics with text summaries<br/>Critic scans for discrepancies and hallucinations")
    UI(["<b>User Interface / Streamlit Dash</b><br/>Trade · Watchlist · No Trade + memo parameters"])

    USER -->|"Ticker / ref link"| P1
    P1 -->|"Normalized ticker"| D1
    D1 -->|"Ticker context"| P2
    D1 -->|"Ticker context"| P4
    P3 -->|"Risk parameters & hard veto status"| P6
    P5 -->|"Qualitative thesis & red flags"| P6
    P6 -->|"Final decision & parameters (JSON)"| UI

    classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
    classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
    classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
    classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46

    class USER,UI slate
    class P1,P2,P3,P4 blue
    class P5,P6 purple
    class D1,D2,D3 green

    style STRUCT   fill:transparent,stroke:#3b82f6,stroke-width:1.5px,stroke-dasharray:5 5
    style RAGTRACK fill:transparent,stroke:#8b5cf6,stroke-width:1.5px,stroke-dasharray:5 5
```
