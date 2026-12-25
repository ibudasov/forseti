"""Offline black-box validation tests for shipped cross-lab Agent Skills."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = REPO_ROOT / ".agents" / "skills"
CLAUDE_SKILLS_LINK = REPO_ROOT / ".claude" / "skills"
CLOUD_SETUP_DIR = SKILLS_ROOT / "cloud-setup"

SKILL_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_SKILL_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_SKILL_MD_LINES = 500

FENCED_CODE_BLOCK_RE = re.compile(r"(?ms)^[ \t]*```[^\n]*\n.*?^[ \t]*```\s*$")
INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
MAKE_INVOCATION_RE = re.compile(r"(?:^|[\s(`\"'])make\s+([^\n;&|`]+)")
BILLING_ID_RE = re.compile(r"\b[0-9A-F]{6}-[0-9A-F]{6}-[0-9A-F]{6}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
TFVARS_ASSIGNMENT_RE = re.compile(r'^(owner_email|billing_account_id)\s*=\s*"([^"]+)"', re.MULTILINE)
MAKEFILE_RULE_RE = re.compile(r"^([A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.-]+)*)\s*:(?!=)")

REPO_PATH_PREFIXES = (
    "infra/",
    ".github/",
    "scripts/",
    "docs/",
    "tests/",
    "app/",
    "agents/",
    "conversational_agent/",
    "migrations/",
    ".agents/",
    ".claude/",
)

REPO_ROOT_FILES = frozenset({
    ".env.example",
    ".env.cloud.example",
    ".env.preflight.example",
    "docker-compose.yml",
    "Dockerfile",
    "Makefile",
    "pyproject.toml",
    "setup.sh",
    "AGENTS.md",
    "README.md",
    "alembic.ini",
})

GENERATED_OR_GITIGNORED_PATHS = frozenset({
    ".env",
    "infra/terraform/bootstrap/terraform.tfvars",
    "infra/terraform/main/terraform.tfvars",
    "infra/terraform/bootstrap/backend.generated.tf",
    "infra/terraform/main/backend.generated.tf",
    "infra/terraform/bootstrap/terraform.tfstate",
    "infra/terraform/bootstrap/terraform.tfstate.backup",
    "infra/terraform/main/apply.tfplan",
    "infra/terraform/main/preview.tfplan",
    "infra/terraform/main/drift.tfplan",
})

PROHIBITED_LAB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Claude shell injection (!`...`)", re.compile(r"!\`[^`\n]+\`")),
    ("positional argument placeholder ($ARGUMENTS)", re.compile(r"\$ARGUMENTS\b")),
    ("positional argument placeholder ($1/$2)", re.compile(r"\$[12]\b")),
    ("Claude fork directive (context: fork)", re.compile(r"(?i)\bcontext\s*:\s*fork\b")),
    ("Claude frontmatter directive (allowed-tools:)", re.compile(r"(?i)\ballowed-tools\s*:")),
    ("Claude frontmatter directive (agent:)", re.compile(r"(?im)^agent\s*:")),
    ("Claude frontmatter directive (hooks:)", re.compile(r"(?im)^hooks\s*:")),
    ("Claude frontmatter directive (user-invocable)", re.compile(r"(?i)\buser-invocable\b")),
    ("Claude frontmatter directive (disable-model-invocation)", re.compile(r"(?i)\bdisable-model-invocation\b")),
    ("agent-specific tool name (run_command)", re.compile(r"\brun_command\b")),
    ("agent-specific tool name (invoke_subagent)", re.compile(r"\binvoke_subagent\b")),
    ("agent-specific tool name (send_message)", re.compile(r"\bsend_message\b")),
    ("agent-specific tool name (BashTool)", re.compile(r"\bBashTool\b")),
    ("local macOS user path (/Users/)", re.compile(r"/Users/")),
    ("client-specific Gemini path (~/.gemini/)", re.compile(r"~/.gemini/")),
)


def _skill_directories() -> list[Path]:
    if not SKILLS_ROOT.is_dir():
        return []
    return sorted(path for path in SKILLS_ROOT.iterdir() if path.is_dir())


def _parse_frontmatter(skill_md: Path) -> tuple[dict[str, Any], str]:
    lines = skill_md.read_text(encoding="utf-8").splitlines()
    assert lines and lines[0].strip() == "---", f"{skill_md} must start with YAML frontmatter delimiter '---'"

    closing_index: int | None = None
    for idx, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing_index = idx
            break
    assert closing_index is not None, f"{skill_md} is missing closing YAML frontmatter delimiter '---'"

    raw_yaml = "\n".join(lines[1:closing_index])
    parsed = yaml.safe_load(raw_yaml)
    assert isinstance(parsed, dict), f"{skill_md} YAML frontmatter must parse to a mapping"
    body = "\n".join(lines[closing_index + 1:])
    return parsed, body


def _cloud_setup_markdown_files() -> list[Path]:
    assert CLOUD_SETUP_DIR.is_dir(), f"Expected skill directory at {CLOUD_SETUP_DIR}"
    files = [CLOUD_SETUP_DIR / "SKILL.md"]
    references_dir = CLOUD_SETUP_DIR / "references"
    if references_dir.is_dir():
        files.extend(sorted(references_dir.glob("*.md")))
    return files


def _strip_fenced_blocks(markdown_text: str) -> str:
    return FENCED_CODE_BLOCK_RE.sub("", markdown_text)


def _is_parameterized_or_ignored_path(token: str) -> bool:
    if any(ch in token for ch in ("<", ">", "*", "?", "{", "}", "...")):
        return True
    if "$" in token or "://" in token:
        return True
    normalized = token.rstrip("/")
    return normalized in GENERATED_OR_GITIGNORED_PATHS


def _normalize_repo_path_token(raw_token: str) -> str | None:
    token = raw_token.strip().strip("\"'`()").rstrip(".,;:")
    if not token or token.startswith("-") or any(ch.isspace() for ch in token):
        return None
    token = re.sub(r"#.*$", "", token)
    token = re.sub(r":\d+(?:-\d+)?$", "", token)
    if token in REPO_ROOT_FILES:
        return token
    if token.startswith(REPO_PATH_PREFIXES):
        return token
    return None


def _collect_valid_repo_paths(tokens: list[str]) -> list[str]:
    extracted: list[str] = []
    for raw_token in tokens:
        candidate = _normalize_repo_path_token(raw_token)
        if candidate is None or _is_parameterized_or_ignored_path(candidate):
            continue
        extracted.append(candidate)
    return extracted


def _extract_repo_paths(markdown_text: str) -> list[str]:
    prose_only = _strip_fenced_blocks(markdown_text)
    extracted = _collect_valid_repo_paths(INLINE_CODE_RE.findall(prose_only))
    for block in FENCED_CODE_BLOCK_RE.findall(markdown_text):
        inner_lines = block.splitlines()[1:-1]
        for line in inner_lines:
            extracted.extend(_collect_valid_repo_paths(line.split()))
    return extracted


def _makefile_targets() -> set[str]:
    targets: set[str] = set()
    for line in (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines():
        if not line or line[0] in ("\t", "#"):
            continue
        match = MAKEFILE_RULE_RE.match(line)
        if not match:
            continue
        for name in match.group(1).split():
            if not name.startswith("."):
                targets.add(name)
    return targets


def _is_ignored_make_token(token: str) -> bool:
    if token.startswith("-") or "=" in token:
        return True
    return any(ch in token for ch in ("<", ">", "[", "]", "{", "}", "$", "|", "*"))


def _targets_from_make_args(args_segment: str) -> list[str]:
    found: list[str] = []
    skip_next = False
    for raw_token in args_segment.split():
        if skip_next:
            skip_next = False
            continue
        token = raw_token.strip("\"'`.,;)")
        if not token or token.startswith("#"):
            break
        if token in ("-f", "-C", "-j", "-o", "-W"):
            skip_next = True
            continue
        if not _is_ignored_make_token(token) and re.fullmatch(r"[A-Za-z0-9_.-]+", token):
            found.append(token)
    return found


def _extract_make_targets(markdown_text: str) -> list[str]:
    candidates: list[str] = []
    prose_only = _strip_fenced_blocks(markdown_text)
    for span in INLINE_CODE_RE.findall(prose_only):
        for match in MAKE_INVOCATION_RE.finditer(span):
            candidates.extend(_targets_from_make_args(match.group(1)))
    for block in FENCED_CODE_BLOCK_RE.findall(markdown_text):
        for line in block.splitlines():
            for match in MAKE_INVOCATION_RE.finditer(line):
                candidates.extend(_targets_from_make_args(match.group(1)))
    return candidates


def _extract_sensitive_example_values() -> set[str]:
    sensitive: set[str] = set()
    tfvars_examples = (
        REPO_ROOT / "infra" / "terraform" / "bootstrap" / "terraform.tfvars.example",
        REPO_ROOT / "infra" / "terraform" / "main" / "terraform.tfvars.example",
    )
    for path in tfvars_examples:
        for _, value in TFVARS_ASSIGNMENT_RE.findall(path.read_text(encoding="utf-8")):
            sensitive.add(value.strip())

    settings_text = (REPO_ROOT / "app" / "settings.py").read_text(encoding="utf-8")
    edgar_match = re.search(r"EDGAR_USER_AGENT.*?default=\"([^\"]+)\"", settings_text, re.DOTALL)
    assert edgar_match is not None, "Could not locate EDGAR_USER_AGENT default in app/settings.py"
    sensitive.update(EMAIL_RE.findall(edgar_match.group(1)))
    assert sensitive, "Expected dynamically extracted sensitive values from repository templates"
    return sensitive


def _validate_skill_directory(skill_dir: Path) -> None:
    skill_md = skill_dir / "SKILL.md"
    assert skill_md.is_file(), f"Missing SKILL.md in {skill_dir}"

    frontmatter, body = _parse_frontmatter(skill_md)
    name = frontmatter.get("name")
    description = frontmatter.get("description")

    assert isinstance(name, str) and name, f"{skill_md} frontmatter 'name' must be a non-empty string"
    assert len(name) <= MAX_SKILL_NAME_LENGTH, f"{skill_md} name exceeds {MAX_SKILL_NAME_LENGTH} chars"
    assert SKILL_NAME_PATTERN.fullmatch(name), f"{skill_md} name {name!r} violates lowercase hyphenated pattern"
    assert name == skill_dir.name, f"{skill_md} name {name!r} must match directory {skill_dir.name!r}"

    assert isinstance(description, str) and description.strip(), (
        f"{skill_md} frontmatter 'description' must be a non-empty string"
    )
    assert len(description) <= MAX_DESCRIPTION_LENGTH, (
        f"{skill_md} description exceeds {MAX_DESCRIPTION_LENGTH} chars"
    )
    assert body.strip(), f"{skill_md} markdown body must not be empty"


def test_all_skills_conform_to_open_agent_skills_spec() -> None:
    skill_dirs = _skill_directories()
    assert skill_dirs, f"No skills found under {SKILLS_ROOT}"
    assert any(path.name == "cloud-setup" for path in skill_dirs), "Expected cloud-setup skill"

    for skill_dir in skill_dirs:
        _validate_skill_directory(skill_dir)


def test_cloud_setup_skill_uses_universal_frontmatter_and_stays_concise() -> None:
    skill_md = CLOUD_SETUP_DIR / "SKILL.md"
    assert skill_md.is_file()

    frontmatter, _ = _parse_frontmatter(skill_md)
    assert set(frontmatter) == {"name", "description"}, (
        f"{skill_md} must only use universal frontmatter fields (name, description); got {sorted(frontmatter)}"
    )

    line_count = len(skill_md.read_text(encoding="utf-8").splitlines())
    assert line_count <= MAX_SKILL_MD_LINES, f"{skill_md} has {line_count} lines (limit {MAX_SKILL_MD_LINES})"


def test_claude_skills_symlink_mirrors_agents_skills() -> None:
    assert CLAUDE_SKILLS_LINK.is_symlink(), f"{CLAUDE_SKILLS_LINK} must be a symlink to .agents/skills"
    raw_target = os.readlink(CLAUDE_SKILLS_LINK)
    assert not os.path.isabs(raw_target), f"{CLAUDE_SKILLS_LINK} must be a relative symlink, got {raw_target!r}"
    assert CLAUDE_SKILLS_LINK.resolve() == SKILLS_ROOT.resolve()

    mirrored_skill = CLAUDE_SKILLS_LINK / "cloud-setup" / "SKILL.md"
    canonical_skill = CLOUD_SETUP_DIR / "SKILL.md"
    assert mirrored_skill.is_file()
    assert mirrored_skill.resolve() == canonical_skill.resolve()
    assert mirrored_skill.read_text(encoding="utf-8") == canonical_skill.read_text(encoding="utf-8")


def test_cloud_setup_contains_no_lab_proprietary_syntax() -> None:
    for md_file in _cloud_setup_markdown_files():
        content = md_file.read_text(encoding="utf-8")
        for label, pattern in PROHIBITED_LAB_PATTERNS:
            assert not pattern.search(content), f"{md_file} contains prohibited syntax ({label})"


def _resolved_relative_links(md_file: Path, skill_root_resolved: Path) -> list[Path]:
    resolved_targets: list[Path] = []
    content = _strip_fenced_blocks(md_file.read_text(encoding="utf-8"))
    for target in MARKDOWN_LINK_RE.findall(content):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        relative_path = target.split("#", 1)[0]
        resolved = (md_file.parent / relative_path).resolve()
        assert resolved.is_relative_to(skill_root_resolved), (
            f"{md_file} link {target!r} escapes {CLOUD_SETUP_DIR}"
        )
        assert resolved.exists(), f"{md_file} contains broken relative link {target!r}"
        resolved_targets.append(resolved)
    return resolved_targets


def test_cloud_setup_relative_markdown_links_resolve() -> None:
    skill_root_resolved = CLOUD_SETUP_DIR.resolve()
    expected_refs = (
        CLOUD_SETUP_DIR / "references" / "parameterization-matrix.md",
        CLOUD_SETUP_DIR / "references" / "verification-and-troubleshooting.md",
    )
    for ref_file in expected_refs:
        assert ref_file.is_file(), f"Missing expected reference file: {ref_file}"

    linked_from_skill_md: set[Path] = set()
    for md_file in _cloud_setup_markdown_files():
        targets = _resolved_relative_links(md_file, skill_root_resolved)
        if md_file.name == "SKILL.md":
            linked_from_skill_md.update(targets)

    for ref_file in expected_refs:
        assert ref_file.resolve() in linked_from_skill_md, f"SKILL.md must link to {ref_file.name}"


def test_cloud_setup_referenced_repo_paths_exist() -> None:
    all_paths: list[str] = []
    for md_file in _cloud_setup_markdown_files():
        all_paths.extend(_extract_repo_paths(md_file.read_text(encoding="utf-8")))

    assert all_paths, "Expected cloud-setup skill to reference repository paths"
    missing = sorted({path for path in all_paths if not (REPO_ROOT / path).exists()})
    assert not missing, f"cloud-setup references non-existent repository paths: {missing}"

    required_references = {
        "infra/terraform/bootstrap/identities.json",
        "infra/terraform/main/variables.tf",
        ".github/workflows/infra.yml",
        ".github/workflows/deploy.yml",
        ".github/workflows/cloud-scorecard.yml",
        "scripts/terraform_cli.py",
    }
    referenced_set = {path.rstrip("/") for path in all_paths}
    assert required_references.issubset(referenced_set), (
        f"cloud-setup is missing required repo references: {sorted(required_references - referenced_set)}"
    )


def test_cloud_setup_make_targets_exist_in_makefile() -> None:
    defined_targets = _makefile_targets()
    referenced_targets: list[str] = []
    for md_file in _cloud_setup_markdown_files():
        referenced_targets.extend(_extract_make_targets(md_file.read_text(encoding="utf-8")))

    assert referenced_targets, "Expected cloud-setup skill to reference Makefile targets"
    unknown = sorted(set(referenced_targets) - defined_targets)
    assert not unknown, f"cloud-setup references undefined Makefile targets: {unknown}"


def test_cloud_setup_contains_no_personal_identifiers_or_billing_ids() -> None:
    sensitive_values = _extract_sensitive_example_values()
    for md_file in _cloud_setup_markdown_files():
        text = md_file.read_text(encoding="utf-8")
        lowered = text.lower()
        for value in sensitive_values:
            assert value.lower() not in lowered, (
                f"{md_file} must not embed personal email/billing ID from repo templates"
            )
        billing_matches = [m for m in BILLING_ID_RE.findall(text) if m != "000000-000000-000000"]
        assert not billing_matches, f"{md_file} must not embed literal GCP billing IDs: {billing_matches}"


def test_cloud_setup_defines_interactive_workflow_and_parameterization() -> None:
    combined = "\n".join(md_file.read_text(encoding="utf-8") for md_file in _cloud_setup_markdown_files())
    lowered = combined.lower()

    assert "gcloud auth list" in combined
    assert "gh auth status" in combined
    assert "confirm" in lowered or "approval" in lowered

    expected_identifiers = (
        "project_id",
        "region",
        "billing_account_id",
        "owner_email",
        "github_repository",
        "github_repository_id",
        "github_owner_id",
        "edgar_user_agent",
        "infra/terraform/bootstrap/variables.tf",
        "identities.json",
        "terraform_cli.py",
        "foundation.tftest.hcl",
        "workloads.tftest.hcl",
        "test_terraform.py",
        "tests/test_cloud_scorecard.py",
        "cloud-scorecard.yml",
        "121",
        "infra-check",
        "test-infra",
        "/verify",
    )
    missing = [token for token in expected_identifiers if token not in combined]
    assert not missing, f"cloud-setup documentation is missing expected parameterization/workflow coverage: {missing}"


@pytest.mark.parametrize("raw,expected", [
    ("`infra/terraform/bootstrap/variables.tf`", ["infra/terraform/bootstrap/variables.tf"]),
    ("`.github/workflows/cloud-scorecard.yml` and `.env.example`", [
        ".github/workflows/cloud-scorecard.yml",
        ".env.example",
    ]),
    ("`infra/terraform/bootstrap/terraform.tfvars`", []),
    ("`<PROJECT_ID>/foo` and `docs/*.md`", []),
    ("`scripts/terraform_cli.py:43`", ["scripts/terraform_cli.py"]),
    ("```bash\ncp .env.example .env\n```", [".env.example"]),
])
def test_repo_path_extractor_filters_placeholders_and_gitignored_files(raw: str, expected: list[str]) -> None:
    assert _extract_repo_paths(raw) == expected


def test_readme_one_prompt_install_section_references_skill_and_valid_targets() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file(), f"Missing {readme_path}"
    readme_text = readme_path.read_text(encoding="utf-8")

    assert "## How to Install & Start (One Prompt, No Coding Required)" in readme_text
    assert ".agents/skills/cloud-setup/SKILL.md" in readme_text
    assert "npx skills add ibudasov/forseti --skill cloud-setup" in readme_text

    resolved_links = _resolved_relative_links(readme_path, REPO_ROOT.resolve())
    assert (REPO_ROOT / "AGENTS.md").resolve() in resolved_links
    assert (CLOUD_SETUP_DIR / "SKILL.md").resolve() in resolved_links

    unknown_targets = sorted(set(_extract_make_targets(readme_text)) - _makefile_targets())
    assert not unknown_targets, f"README.md references undefined Makefile targets: {unknown_targets}"
