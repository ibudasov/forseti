# Mermaid Diagram Instructions

All Mermaid diagrams in this repository (`README.md`, `docs/`, `wiki/`) must follow this portable, Light/Dark-mode-safe **Soft Pastel** format so they render cleanly across GitHub, VS Code, JetBrains, and Obsidian.

## Compatibility Rules

- **Init block:** Use `%%{init: {"flowchart": {"curve": "basis", "nodeSpacing": 35, "rankSpacing": 55}}}%%` for flowcharts (adjust spacing slightly if needed). Never set `theme` or `themeVariables` so GitHub and editors auto-switch canvas, arrows, and edge-label backgrounds between Light and Dark mode.
- **Avoid non-portable features:** Do not use `layout: elk`, `look: handDrawn`, or Mermaid v11 `@{ shape: ... }` syntax.
- **HTML tags:** Only use `<b>` and `<br/>` inside node labels (avoid `<small>`, `<i>`, `<span>`, or inline CSS, which strict sanitizers strip). Always quote labels containing punctuation or special characters.
- **No hardcoded link colors:** Avoid `linkStyle` color overrides so edge strokes and labels adapt cleanly to both Light and Dark mode.

## Visual & Layout Guidelines

- **Keep diagrams focused:** Prefer `flowchart LR` for flows/pipelines (or `TB` when vertical hierarchy is clearer) and split diagrams past ~10–12 nodes into focused views to avoid arrow crossings.
- **Declare nodes in visual order** and mix `direction TB` / `direction LR` inside subgraphs to keep aspect ratios compact.
- **Node shapes:**
  - `([...])` pill for external callers, actors, inputs/outputs, and triggers
  - `(...)` rounded rectangle for services, stages, agents, and jobs
  - `[(...)]` cylinder for databases, shared state / blackboard, and object stores
  - Avoid sharp `[...]` boxes unless denoting a hard external boundary.
- **Two-tier labels:** Use `<b>Title</b><br/>Short subtitle` for clear visual hierarchy.
- **Subgraphs:** Always style subgraphs with `fill:transparent` and dashed borders so subgraph titles remain legible in both Light and Dark mode:
  ```mermaid
  style GROUP_ID fill:transparent,stroke:#64748b,stroke-width:1.5px,stroke-dasharray:5 5
  ```
  (Use `stroke:#3b82f6` for the primary/core system boundary, or `stroke:#8b5cf6` for an AI/agent subgraph.)

## Standard Soft Pastel Palette

Always specify `fill`, `stroke`, and `color` together on every `classDef` (limit to 4 semantic roles):

```mermaid
classDef slate  fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,color:#0f172a
classDef blue   fill:#dbeafe,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a
classDef purple fill:#ede9fe,stroke:#8b5cf6,stroke-width:1.5px,color:#4c1d95
classDef green  fill:#d1fae5,stroke:#10b981,stroke-width:1.5px,color:#065f46
```

- `slate` — external callers, actors, triggers, observability, inputs/outputs
- `blue` — deterministic logic, APIs, control components, jobs, runtime services
- `purple` — AI / LLM agents, RAG, embeddings, evaluators/critics
- `green` — databases, object storage, shared state / blackboard, read-only verifiers
