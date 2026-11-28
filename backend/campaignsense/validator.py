"""Grounding validator: every number and entity in the report must trace to a tool output.

How it works
1. Collect every number in the tool outputs THE FINDING CITES (plus x100 / /100 and absolute values,
   because "CTR 1.2%" may come from 0.012 and "fell 35%" from -35.0).
2. Pull the numbers out of each finding's text. Dates and IDs like "AS03" are
   stripped first so they are not mistaken for claims.
3. A number is supported if it matches a ledger number at the precision it was
   written with (e.g. "3.1" matches 3.14), or within 1% relative.
4. Named ad sets / campaigns must exist in the data, and cited evidence IDs must
   exist in the ledger.
Findings with any unsupported claim are removed from the report and listed
separately with the reason, so nothing is silently hidden.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|"
                     r"Oct|Nov|Dec)[a-z]*\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|"
                     r"Dec)[a-z]*\s+\d{1,2}\b", re.IGNORECASE)
ID_RE = re.compile(r"\b(?:AS|E)\d+\b|\bCampaign [A-Z]\b")
NUM_RE = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s?%|x\b)?")
ENTITY_RE = re.compile(r"\bAS\d+\b|\bCampaign [A-Z]\b")
# Small integers used as plain language ("top 3 factors", "2 ad sets") are not metric claims.
IGNORE_SMALL_INTS = set(range(0, 11))


def _walk_numbers(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_numbers(v, out)
    elif isinstance(obj, list | tuple):
        for v in obj:
            _walk_numbers(v, out)
    elif isinstance(obj, str):
        # numbers embedded in strings, e.g. method descriptions ("28-day")
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.append(float(m))


def ledger_numbers(ledger: dict[str, dict[str, Any]]) -> list[float]:
    raw: list[float] = []
    for entry in ledger.values():
        _walk_numbers(entry.get("result"), raw)
        _walk_numbers(entry.get("args"), raw)
    expanded = set()
    for x in raw:
        for v in (x, abs(x), x * 100, abs(x) * 100, x / 100):
            expanded.add(round(v, 6))
    return sorted(expanded)


def extract_claims(text: str) -> list[tuple[str, float, int]]:
    """Return (token, value, decimals) for each numeric claim in text."""
    cleaned = ENTITY_RE.sub(" ", DATE_RE.sub(" ", ID_RE.sub(" ", text)))
    claims = []
    for tok in NUM_RE.findall(cleaned):
        num = re.sub(r"[^\d.\-]", "", tok)
        if num in {"", "-", "."}:
            continue
        try:
            value = float(num)
        except ValueError:
            continue
        decimals = len(num.split(".")[1]) if "." in num else 0
        if decimals == 0 and "%" not in tok and "$" not in tok and abs(value) in IGNORE_SMALL_INTS:
            continue
        claims.append((tok.strip(), value, decimals))
    return claims


def is_supported(value: float, decimals: int, numbers: list[float]) -> bool:
    half_unit = 0.5 * 10 ** (-decimals) + 1e-9
    for n in numbers:
        if abs(n - value) <= half_unit:
            return True
        if n != 0 and abs(n - value) / abs(n) <= 0.01:
            return True
    return False


@dataclass
class ValidationResult:
    findings: list[dict[str, Any]] = field(default_factory=list)
    removed: list[dict[str, Any]] = field(default_factory=list)
    total_claims: int = 0
    supported_claims: int = 0

    @property
    def grounding_rate(self) -> float | None:
        return self.supported_claims / self.total_claims if self.total_claims else None


def finding_text(f: dict[str, Any]) -> str:
    return " ".join(str(f.get(k, "")) for k in ("title", "claim", "action"))


def validate_report(
    findings: list[dict[str, Any]],
    ledger: dict[str, dict[str, Any]],
    known_entities: set[str],
) -> ValidationResult:
    res = ValidationResult()
    for f in findings:
        text = finding_text(f)
        problems: list[str] = []
        claims = extract_claims(text)
        evidence = [e for e in f.get("evidence", []) if isinstance(e, str)]
        # Only numbers from the evidence this finding cites count as support.
        numbers = ledger_numbers({e: ledger[e] for e in evidence if e in ledger})
        for tok, value, dec in claims:
            res.total_claims += 1
            if is_supported(value, dec, numbers):
                res.supported_claims += 1
            else:
                problems.append(f"number '{tok}' not found in any tool output")
        for ent in set(ENTITY_RE.findall(text)):
            res.total_claims += 1
            if ent in known_entities:
                res.supported_claims += 1
            else:
                problems.append(f"'{ent}' does not exist in the data")
        bad_ids = [e for e in evidence if e not in ledger]
        if bad_ids:
            problems.append(f"cited evidence {bad_ids} does not exist")
        if not evidence:
            problems.append("no evidence cited")

        checked = dict(f)
        checked["numeric_claims"] = len(claims)
        if problems:
            checked["status"] = "removed"
            checked["problems"] = problems
            res.removed.append(checked)
            continue
        # Downgrade confidence when the cited tool output warned about thin data.
        notes = [ledger[e]["result"].get("data_note") for e in evidence]
        insufficient = any(ledger[e]["result"].get("status") == "insufficient_data"
                           for e in evidence)
        if any(notes) or insufficient:
            checked["confidence"] = "low"
            checked["confidence_note"] = "Cited data was flagged as thin by the tool."
        checked["status"] = "verified"
        res.findings.append(checked)
    return res
