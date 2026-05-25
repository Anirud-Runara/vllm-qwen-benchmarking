"""
Generates synthetic prompts that approximate target token lengths.

Supports two modes:
1. JSONL-based (preferred): loads profiles from assignment_prompts.jsonl,
   repeats the context_unit until the target token count is reached, and
   wraps the result in a structured (system, user) PromptPair.
2. Filler-based (fallback): stacks a generic code-review paragraph into a
   single string — kept for backward-compatibility.

JSONL profile → context-size mapping
--------------------------------------
  1k   → chat_session
  8k   → parallel_code_generation
  32k  → synthetic_code_context
  64k  → long_context_code_review
  128k → long_context_code_review
  multi-user  → parallel_code_generation
  stability   → sustained_throughput
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Filler-based constants  (legacy / fallback)
# ---------------------------------------------------------------------------

# Approximate tokens per filler paragraph (measured with tiktoken cl100k_base)
_FILLER_TOKENS = 120

_FILLER_PARAGRAPH = (
    "Please review the following Python module and provide detailed feedback "
    "on code style, performance bottlenecks, error handling, test coverage, "
    "documentation quality, and any potential security vulnerabilities. "
    "Explain each issue clearly and suggest concrete improvements with example "
    "code where relevant. Consider edge cases and thread safety as well. "
)

_CODE_SNIPPET = '''
def process_data(records: list[dict]) -> list[dict]:
    results = []
    for record in records:
        if record.get("active"):
            transformed = {
                "id": record["id"],
                "value": record["value"] * 2,
                "label": record.get("label", "unknown"),
            }
            results.append(transformed)
    return results
'''

CONTEXT_CONFIGS: dict[str, int] = {
    "1k": 1_000,
    "8k": 8_000,
    "32k": 32_000,
    "64k": 64_000,
    "128k": 128_000,
}

# Subsets used by each scenario
SINGLE_USER_CONTEXTS = ("1k", "8k", "128k")
LONG_CONTEXT_CONTEXTS = ("32k", "64k", "128k")


def build_prompt(target_tokens: int) -> str:
    """Legacy: build a plain string prompt of ~target_tokens length."""
    units_needed = max(1, target_tokens // _FILLER_TOKENS)
    body = _FILLER_PARAGRAPH * units_needed
    return body + _CODE_SNIPPET


def get_prompts(labels: list[str] | None = None) -> dict[str, str]:
    """Legacy: return dict mapping context size label -> plain prompt string."""
    configs = CONTEXT_CONFIGS
    if labels is not None:
        configs = {k: v for k, v in CONTEXT_CONFIGS.items() if k in labels}
    return {label: build_prompt(tokens) for label, tokens in configs.items()}


# ---------------------------------------------------------------------------
# JSONL-based prompt profiles
# ---------------------------------------------------------------------------

# Approximate characters per token for Qwen/code models (~4 chars/tok)
_CHARS_PER_TOKEN: float = 4.0

# Which JSONL profile to use for each context-size label
_CONTEXT_TO_PROFILE: dict[str, str] = {
    "1k":   "chat_session",
    "8k":   "parallel_code_generation",
    "32k":  "synthetic_code_context",
    "64k":  "long_context_code_review",
    "128k": "long_context_code_review",
}

# Which JSONL profile to use for scenario-level prompts
_SCENARIO_TO_PROFILE: dict[str, str] = {
    "multi":     "parallel_code_generation",
    "stability": "sustained_throughput",
}


@dataclass
class PromptPair:
    """A structured (system, user) prompt pair built from a JSONL profile."""

    system: str
    user: str
    profile: str
    workload_type: str


def load_jsonl_profiles(path: str | Path) -> dict[str, dict]:
    """Load assignment_prompts.jsonl; returns dict keyed by prompt_profile."""
    profiles: dict[str, dict] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                entry = json.loads(line)
                profiles[entry["prompt_profile"]] = entry
    return profiles


def _build_pair_from_profile(profile: dict, target_tokens: int) -> PromptPair:
    """
    Repeat context_unit until user content reaches ~target_tokens, then
    append final_instruction.  Token count is estimated via char length.
    """
    unit: str = profile["context_unit"]
    unit_tokens = max(1, int(len(unit) / _CHARS_PER_TOKEN))
    reps = max(1, target_tokens // unit_tokens)
    user_content = (unit * reps) + "\n" + profile["final_instruction"]
    return PromptPair(
        system=profile["system_instruction"],
        user=user_content,
        profile=profile["prompt_profile"],
        workload_type=profile["workload_type"],
    )


def get_prompt_pairs(
    labels: list[str],
    jsonl_path: str | Path,
) -> dict[str, PromptPair]:
    """
    Return a dict mapping context-size labels (e.g. '1k', '8k') to
    PromptPair instances built from the JSONL profiles.

    Falls back to a generic filler pair when a profile is missing.
    """
    profiles = load_jsonl_profiles(jsonl_path)
    result: dict[str, PromptPair] = {}
    for label in labels:
        tokens = CONTEXT_CONFIGS[label]
        profile_name = _CONTEXT_TO_PROFILE.get(label, "chat_session")
        profile = profiles.get(profile_name)
        if profile is None:
            result[label] = PromptPair(
                system="You are a helpful coding assistant.",
                user=build_prompt(tokens),
                profile="fallback",
                workload_type="generic",
            )
        else:
            result[label] = _build_pair_from_profile(profile, tokens)
    return result


def get_scenario_prompt_pair(
    scenario: str,
    jsonl_path: str | Path,
    target_tokens: int = 1_000,
) -> PromptPair:
    """
    Return a single PromptPair for scenario-level benchmarks
    (multi-user, stability) that do not vary by context size.
    """
    profiles = load_jsonl_profiles(jsonl_path)
    profile_name = _SCENARIO_TO_PROFILE.get(scenario, "chat_session")
    profile = profiles.get(profile_name) or next(iter(profiles.values()))
    return _build_pair_from_profile(profile, target_tokens)
