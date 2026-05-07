"""
Schema Mapper — extracts canonical metrics from heterogeneous codebase outputs.

The harness collects every JSON / log file the codebase produced. This module
maps those blobs into a canonical dict like {clean_accuracy: 0.65, train_loss: 1.2}
that the paper's success_predicate can be evaluated against.

Two-stage strategy:
  1. Deterministic regex/key heuristic over flat key paths — handles the common
     cases (`{"clean_accuracy": 0.65}`, `{"results": {"top1": 0.65}}`) with no
     LLM cost.
  2. LLM fallback (MiniMax-M2.7) when the heuristic finds nothing — given the
     blobs and the required keys, return JSONPath-like dotted paths.

Every returned path is RESOLVED in-process before acceptance and must point to
a finite scalar. The harness then writes its own metrics.json from the resolved
values; the wrapper has no opportunity to inject anything.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# Allow `python -m eval_v3.metric_mapper` execution.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.utils.llm_client import call_minimax, set_backend  # noqa: E402


# ---------------------------------------------------------------------------
# Heuristic name patterns. v2 sources patterns from the protocol's
# success_predicate.required_outputs section so each paper can declare its own
# canonical keys + regex aliases. _DEFAULT_KEY_PATTERNS is the fallback when a
# protocol doesn't declare patterns for a key (e.g. legacy `clean_accuracy`).
# ---------------------------------------------------------------------------

_DEFAULT_KEY_PATTERNS: dict[str, list[re.Pattern]] = {
    "clean_accuracy": [
        re.compile(r"^clean[_\s]*acc(uracy)?$", re.I),
        re.compile(r"^accuracy$", re.I),
        re.compile(r"^acc$", re.I),
        re.compile(r"^top[_\s-]?1$", re.I),
        re.compile(r"^top1[_\s]*acc(uracy)?$", re.I),
        re.compile(r"^zeroshot[_\s]*(acc|accuracy|top1)$", re.I),
    ],
    "train_loss": [
        re.compile(r"^train[_\s]*loss$", re.I),
        re.compile(r"^loss$", re.I),
        re.compile(r"^final[_\s]*loss$", re.I),
        re.compile(r"^avg[_\s]*loss$", re.I),
        re.compile(r"^mean[_\s]*loss$", re.I),
    ],
}


def _compile_patterns(raw: list[str] | None, key: str) -> list[re.Pattern]:
    """Compile a list of regex strings (from protocol YAML) into Pattern objects.
    Falls back to _DEFAULT_KEY_PATTERNS[key] if `raw` is None/empty."""
    if raw:
        return [re.compile(p, re.I) for p in raw]
    return _DEFAULT_KEY_PATTERNS.get(key, [re.compile(rf"^{re.escape(key)}$", re.I)])


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Yield {dotted_path: scalar} for nested dicts/lists. Lists indexed by integer."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(v, key))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            key = f"{prefix}[{i}]"
            out.update(_flatten(v, key))
    else:
        out[prefix] = d
    return out


def _heuristic_match(blob: Any, patterns: list[re.Pattern]) -> tuple[str, Any] | None:
    """Find a matching scalar in `blob` using regex on the leaf key name."""
    flat = _flatten(blob)
    for path, value in flat.items():
        leaf = path.rsplit(".", 1)[-1]
        leaf = leaf.split("[")[0]
        for pat in patterns:
            if pat.match(leaf):
                # Coerce list[float] → final element if applicable
                if isinstance(value, (list, tuple)) and value and isinstance(value[-1], (int, float)):
                    return path, float(value[-1])
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return path, float(value)
    return None


def _resolve_path(blob: Any, path: str) -> Any:
    """Resolve a dotted path with bracket-indexed lists. Returns None on miss."""
    cur = blob
    # Split on '.' but keep '[N]' segments attached.
    tokens = re.split(r"\.(?![^\[]*\])", path) if path else []
    for tok in tokens:
        m = re.match(r"^([^\[]+)?(?:\[(\d+)\])?$", tok)
        if not m:
            return None
        name, idx = m.group(1), m.group(2)
        if name:
            if not isinstance(cur, dict) or name not in cur:
                return None
            cur = cur[name]
        if idx is not None:
            i = int(idx)
            if not isinstance(cur, list) or i >= len(cur):
                return None
            cur = cur[i]
    return cur


def _scalar_or_none(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, str):
        try:
            f = float(v)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def gather_blobs(paths: list[Path], max_chars_each: int = 8000) -> dict[str, Any]:
    """Read each file path and parse as JSON. Non-JSON / unreadable files are skipped."""
    out: dict[str, Any] = {}
    for p in paths:
        if not p.is_file():
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        if len(text) > max_chars_each:
            text = text[:max_chars_each]
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        out[str(p)] = parsed
    return out


def heuristic_extract(blobs: dict[str, Any], required_keys: list[str],
                      patterns_by_key: dict[str, list[re.Pattern]] | None = None) -> dict[str, dict]:
    """Stage 1: regex/key-name heuristic. Returns {key: {path, value, source}}.

    patterns_by_key (v2): maps canonical key -> compiled regex list. If None or
    a key is missing, falls back to _DEFAULT_KEY_PATTERNS for that key.
    """
    patterns_by_key = patterns_by_key or {}
    found: dict[str, dict] = {}
    for key in required_keys:
        pats = patterns_by_key.get(key) or _compile_patterns(None, key)
        for source, blob in blobs.items():
            hit = _heuristic_match(blob, pats)
            if hit is not None:
                path, value = hit
                found[key] = {"value": float(value), "source": source, "path": path,
                              "method": "heuristic"}
                break
    return found


# ---------------------------------------------------------------------------
# LLM fallback
# ---------------------------------------------------------------------------

_SYSTEM = """You map heterogeneous JSON blobs to canonical metric keys.

You receive: a set of JSON files emitted by a codebase, and a list of canonical
metric names (e.g. "clean_accuracy", "train_loss") the harness needs.

For each canonical key, return either:
  - a JSONPath-style dotted path into one of the supplied files pointing at a
    finite numeric scalar, OR
  - null if no plausible mapping exists in any file.

Output a single JSON object — no prose, no markdown fences, no tool calls:

{
  "<canonical_key>": {"source": "<file path>", "path": "<dotted.path[0]>"} | null,
  ...
}

Rules:
- Only return paths that resolve to a finite scalar number. Do not invent paths.
- If multiple files contain plausible matches, prefer the most specific name
  (e.g. "clean_accuracy" over generic "accuracy"; "train_loss" over "val_loss").
- For each canonical key, the protocol may declare regex aliases (shown
  beside the key in the user prompt under `aliases`). Prefer leaf names
  that match an alias over leaf names with only semantic similarity. The
  aliases are the protocol's authoritative contract; semantic matching is
  the last resort, used only when no leaf name matches any alias.
- Lists of numbers are acceptable if the path resolves to the LAST element
  (use `[N]` index where N is the last position).
- A canonical key with no good match in any file MUST map to null.
"""


def _build_user_prompt(blobs: dict[str, Any], required_keys: list[str],
                        patterns_by_key: dict[str, list[re.Pattern]] | None = None) -> str:
    if patterns_by_key:
        lines = [
            "## required canonical keys",
            "For each canonical key the protocol declares regex aliases that the",
            "JSON's leaf key name should match. Prefer matches against these",
            "aliases over semantic-similarity guesses.",
            "",
        ]
        for key in required_keys:
            pats = patterns_by_key.get(key) or []
            if pats:
                aliases = [p.pattern for p in pats]
                lines.append(f"- `{key}` — aliases (regex): {aliases}")
            else:
                lines.append(f"- `{key}` — no aliases declared; use semantic match.")
        keys_block = "\n".join(lines) + "\n"
    else:
        keys_block = f"## required canonical keys\n{required_keys}\n"

    pieces = [keys_block, "## files\n"]
    for source, blob in blobs.items():
        try:
            blob_str = json.dumps(blob, indent=2)
        except (TypeError, ValueError):
            blob_str = repr(blob)
        if len(blob_str) > 6000:
            blob_str = blob_str[:6000] + "\n  ...truncated..."
        pieces.append(f"### {source}\n```json\n{blob_str}\n```\n")
    pieces.append("Return the mapping JSON now.")
    return "\n".join(pieces)


def _parse_mapping_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<minimax:[^>]*>.*?</minimax:[^>]*>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?\s*", "", text).strip("`").strip()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in mapper response: {text[:200]!r}")
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if escape:
            escape = False; continue
        if ch == "\\" and in_str:
            escape = True; continue
        if ch == '"':
            in_str = not in_str; continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"unbalanced JSON in mapper response: {text[:200]!r}")


async def _call_mapper(blobs: dict[str, Any], required_keys: list[str],
                        patterns_by_key: dict[str, list[re.Pattern]] | None = None) -> dict[str, Any]:
    set_backend("minimax")
    text = await call_minimax(
        messages=[{"role": "user",
                   "content": _build_user_prompt(blobs, required_keys, patterns_by_key)}],
        system=_SYSTEM, max_tokens=2048, temperature=0.0,
        stage="eval_metric_mapper",
    )
    return _parse_mapping_json(text)


def llm_extract(blobs: dict[str, Any], required_keys: list[str],
                patterns_by_key: dict[str, list[re.Pattern]] | None = None) -> dict[str, dict]:
    """Stage 2: LLM-suggested paths, validated by re-resolution.

    patterns_by_key (v2): per-key compiled regex aliases from the protocol.
    Passed through to the prompt so the LLM prefers aliased matches over
    pure semantic similarity.
    """
    if not blobs:
        return {}
    try:
        mapping = asyncio.run(_call_mapper(blobs, required_keys, patterns_by_key))
    except Exception as e:
        return {"_error": {"value": None, "source": None, "path": None,
                            "method": "llm_failed", "error": str(e)}}
    out: dict[str, dict] = {}
    for key, spec in mapping.items():
        if not isinstance(spec, dict):
            continue
        source = spec.get("source")
        path = spec.get("path")
        if not source or not path or source not in blobs:
            continue
        raw = _resolve_path(blobs[source], path)
        scalar = _scalar_or_none(raw)
        if scalar is None:
            continue
        out[key] = {"value": scalar, "source": source, "path": path, "method": "llm"}
    return out


# ---------------------------------------------------------------------------
# Top-level: heuristic first, LLM fallback for unfilled keys
# ---------------------------------------------------------------------------

def extract_metrics(json_paths: list[Path], required_keys: list[str],
                    patterns_by_key: dict[str, list[re.Pattern]] | None = None) -> dict[str, dict]:
    """
    Map files to canonical metrics. Returns {key: {value, source, path, method}}.
    Missing keys are simply absent from the output.

    patterns_by_key (v2 only): per-key compiled regex list, sourced from the
    paper's protocol YAML. If a key is missing here, _DEFAULT_KEY_PATTERNS is
    used; if that also has no patterns, the key name itself is used as the
    sole pattern.
    """
    blobs = gather_blobs(json_paths)
    found = heuristic_extract(blobs, required_keys, patterns_by_key)
    missing = [k for k in required_keys if k not in found]
    if missing and blobs:
        sub_patterns = ({k: v for k, v in patterns_by_key.items() if k in missing}
                        if patterns_by_key else None)
        llm_found = llm_extract(blobs, missing, sub_patterns)
        for k, v in llm_found.items():
            if k in missing:
                found[k] = v
    return found


def patterns_from_protocol(predicate: dict | None) -> dict[str, list[re.Pattern]]:
    """Compile regex patterns from a protocol's success_predicate.required_outputs.
    Expected YAML shape:

        success_predicate:
          required_outputs:
            <canonical_key>:
              patterns: ["^...$", "^...$"]   # optional; defaults to _DEFAULT_KEY_PATTERNS[key]
              description: "..."             # ignored, doc-only
          assertions:
            - ...
    """
    if not predicate:
        return {}
    ro = predicate.get("required_outputs") or {}
    out: dict[str, list[re.Pattern]] = {}
    if isinstance(ro, dict):
        for key, spec in ro.items():
            if isinstance(spec, dict):
                pats = spec.get("patterns")
            elif isinstance(spec, list):
                pats = spec
            else:
                pats = None
            out[key] = _compile_patterns(pats, key)
    elif isinstance(ro, list):
        # legacy v1 form: required_outputs is just a list of canonical keys
        for key in ro:
            out[key] = _compile_patterns(None, key)
    return out


# ---------------------------------------------------------------------------
# CLI for inspection
# ---------------------------------------------------------------------------

def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", nargs="+", required=True, type=Path)
    ap.add_argument("--keys", nargs="+", default=["clean_accuracy", "train_loss"])
    args = ap.parse_args()
    out = extract_metrics(args.paths, args.keys)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    _main()
