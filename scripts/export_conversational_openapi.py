"""Export the filtered conversational-agent OpenAPI snapshot from app.main."""
from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterator, Set as AbstractSet
import copy
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "conversational_agent" / "openapi.json"
TARGET_OPERATION_IDS: frozenset[str] = frozenset(
    {
        "analyze_ticker",
        "get_ticker",
        "get_ticker_evidence",
        "get_run",
        "run_screening",
        "list_universe",
    }
)
HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
)
COMPONENT_REF_PREFIX = "#/components/"


def _iter_refs(node: Any) -> Iterator[str]:
    stack: list[Any] = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            ref_value = current.get("$ref")
            if isinstance(ref_value, str):
                yield ref_value
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


def _parse_component_ref(ref: str) -> tuple[str, str] | None:
    if not ref.startswith(COMPONENT_REF_PREFIX):
        if ref.startswith("#/"):
            raise ValueError(f"Unsupported local $ref outside components: {ref}")
        return None
    remainder = ref[len(COMPONENT_REF_PREFIX):]
    if "/" not in remainder:
        raise ValueError(f"Malformed component $ref: {ref}")
    section, raw_name = remainder.split("/", 1)
    if not section or not raw_name or "/" in raw_name:
        raise ValueError(f"Malformed component $ref: {ref}")
    name = raw_name.replace("~1", "/").replace("~0", "~")
    return section, name


def _filter_path_item(
    path_item: Any,
    target_operation_ids: AbstractSet[str],
    seen_ids: set[str],
) -> tuple[dict[str, Any], bool]:
    if not isinstance(path_item, dict):
        return {}, False
    metadata: dict[str, Any] = {}
    kept_operations: dict[str, Any] = {}
    for key, value in path_item.items():
        if key.lower() not in HTTP_METHODS:
            metadata[key] = copy.deepcopy(value)
            continue
        if not isinstance(value, dict):
            continue
        operation_id = value.get("operationId")
        if not isinstance(operation_id, str) or operation_id not in target_operation_ids:
            continue
        if operation_id in seen_ids:
            raise ValueError(f"Duplicate target operationId: {operation_id}")
        seen_ids.add(operation_id)
        kept_operations[key] = copy.deepcopy(value)
    if not kept_operations:
        return {}, False
    return {**metadata, **kept_operations}, True


def _filter_paths(
    paths: dict[str, Any],
    target_operation_ids: AbstractSet[str],
) -> tuple[dict[str, Any], set[str]]:
    filtered_paths: dict[str, Any] = {}
    seen_ids: set[str] = set()
    for path, path_item in paths.items():
        filtered_item, has_operations = _filter_path_item(
            path_item, target_operation_ids, seen_ids
        )
        if has_operations:
            filtered_paths[path] = filtered_item
    return filtered_paths, seen_ids


def _collect_component_refs(
    root: Any,
    raw_components: dict[str, Any],
) -> dict[str, set[str]]:
    visited: dict[str, set[str]] = {}
    queue: deque[str] = deque(_iter_refs(root))
    while queue:
        parsed = _parse_component_ref(queue.popleft())
        if parsed is None:
            continue
        section, name = parsed
        section_entries = raw_components.get(section)
        if not isinstance(section_entries, dict) or name not in section_entries:
            raise ValueError(f"Dangling component $ref: #/components/{section}/{name}")
        section_visited = visited.setdefault(section, set())
        if name in section_visited:
            continue
        section_visited.add(name)
        queue.extend(_iter_refs(section_entries[name]))
    return visited


def _prune_components(
    filtered_spec: dict[str, Any],
    raw_components: dict[str, Any],
) -> dict[str, Any]:
    refs_by_section = _collect_component_refs(filtered_spec, raw_components)
    pruned: dict[str, Any] = {}
    for section in sorted(refs_by_section):
        names = refs_by_section[section]
        if not names:
            continue
        source_section = raw_components[section]
        pruned[section] = {
            name: copy.deepcopy(source_section[name]) for name in sorted(names)
        }
    return pruned


def build_filtered_openapi_spec(
    raw_spec: dict[str, Any],
    target_operation_ids: AbstractSet[str] = TARGET_OPERATION_IDS,
) -> dict[str, Any]:
    """Filter an OpenAPI spec to target operationIds and prune unused components."""
    raw_paths = raw_spec.get("paths")
    if not isinstance(raw_paths, dict):
        raise ValueError("OpenAPI spec must contain a 'paths' mapping")

    filtered_paths, found_ids = _filter_paths(raw_paths, target_operation_ids)
    missing_ids = sorted(set(target_operation_ids) - found_ids)
    if missing_ids:
        raise ValueError(f"Missing target operationIds: {', '.join(missing_ids)}")

    filtered_spec: dict[str, Any] = {
        key: copy.deepcopy(value)
        for key, value in raw_spec.items()
        if key not in {"paths", "components", "webhooks"}
    }
    filtered_spec["paths"] = filtered_paths

    raw_components = raw_spec.get("components")
    if isinstance(raw_components, dict):
        pruned_components = _prune_components(filtered_spec, raw_components)
        if pruned_components:
            filtered_spec["components"] = pruned_components
    return filtered_spec


def render_openapi_json(spec: dict[str, Any]) -> str:
    """Serialize an OpenAPI spec deterministically with sorted keys."""
    return json.dumps(spec, indent=2, sort_keys=True) + "\n"


def export_openapi_snapshot(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    *,
    check: bool = False,
    raw_spec: dict[str, Any] | None = None,
) -> int:
    """Write or verify the filtered OpenAPI JSON snapshot."""
    if raw_spec is None:
        from app.main import app

        raw_spec = app.openapi()

    filtered_spec = build_filtered_openapi_spec(raw_spec)
    rendered = render_openapi_json(filtered_spec)

    if check:
        if not output_path.exists():
            print(f"OpenAPI snapshot missing: {output_path}", file=sys.stderr)
            return 1
        current = output_path.read_text(encoding="utf-8")
        if current != rendered:
            print(
                f"OpenAPI snapshot is out of date: {output_path}. "
                "Run python -m scripts.export_conversational_openapi to regenerate.",
                file=sys.stderr,
            )
            return 1
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the OpenAPI snapshot file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the existing snapshot matches app.openapi() without writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return export_openapi_snapshot(output_path=args.output, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
