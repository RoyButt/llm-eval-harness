"""Turn results into summary metrics and a Markdown report."""
from __future__ import annotations

import json
from dataclasses import asdict
from statistics import mean

from .core import Result, Suite


def summarize(results: list[Result], suite: Suite) -> dict[str, dict]:
    abstain_ids = {c.id for c in suite.cases if c.expect_abstain}
    out = {}
    for variant in dict.fromkeys(r.variant for r in results):
        rs = [r for r in results if r.variant == variant]
        judged = [r for r in rs if r.verdict]
        answerable = [r for r in judged if r.case_id not in abstain_ids]
        unanswerable = [r for r in judged if r.case_id in abstain_ids]
        out[variant] = {
            "cases": len(rs),
            "pass_rate": sum(r.passed for r in rs) / len(rs),
            "mean_correctness": mean(r.verdict.correctness for r in answerable) if answerable else None,
            "hallucination_rate": sum(bool(r.verdict.unsupported_claims) for r in judged) / len(judged) if judged else None,
            "abstention_accuracy": sum(r.verdict.abstained for r in unanswerable) / len(unanswerable) if unanswerable else None,
            "instruction_following": sum(r.verdict.follows_instructions for r in judged) / len(judged) if judged else None,
            "rule_failures": sum(bool(r.rule_failures) for r in rs),
            "errors": sum(r.error is not None for r in rs),
            "mean_latency_s": mean(r.latency_s for r in rs if not r.error) if any(not r.error for r in rs) else None,
            "tokens_in": sum(r.input_tokens for r in rs),
            "tokens_out": sum(r.output_tokens for r in rs),
        }
    return out


def _fmt(v, pct=False):
    if v is None:
        return "–"
    if pct:
        return f"{v:.0%}"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def to_markdown(results: list[Result], suite: Suite, model: str, judge_model: str) -> str:
    summary = summarize(results, suite)
    variants = list(summary)
    lines = [f"# Eval report: {suite.name}", "",
             f"Model under test: `{model}` · Judge: `{judge_model}` · {len(suite.cases)} cases × {len(variants)} prompt variants", "",
             "## Summary", "",
             "| Metric | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    rows = [("Pass rate", "pass_rate", True), ("Mean correctness (1-5, answerable)", "mean_correctness", False),
            ("Hallucination rate", "hallucination_rate", True), ("Abstains when it should", "abstention_accuracy", True),
            ("Follows format instructions", "instruction_following", True), ("Cases with rule failures", "rule_failures", False),
            ("API errors", "errors", False), ("Mean latency (s)", "mean_latency_s", False),
            ("Tokens in / out", None, False)]
    for label, key, pct in rows:
        if key is None:
            cells = [f"{summary[v]['tokens_in']:,} / {summary[v]['tokens_out']:,}" for v in variants]
        else:
            cells = [_fmt(summary[v][key], pct) for v in variants]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    by = {(r.variant, r.case_id): r for r in results}
    lines += ["", "## Per case", "", "| Case | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    for c in suite.cases:
        cells = []
        for v in variants:
            r = by[(v, c.id)]
            if r.error:
                cells.append("⚠️ error")
            elif r.verdict:
                cells.append(("✅" if r.passed else "❌") + f" {r.verdict.correctness}/5"
                             + (" · halluc." if r.verdict.unsupported_claims else ""))
        lines.append(f"| `{c.id}` | " + " | ".join(cells) + " |")

    diffs = [c for c in suite.cases if len({by[(v, c.id)].passed for v in variants}) > 1]
    if diffs:
        lines += ["", "## Where the variants disagree", ""]
        for c in diffs:
            lines += [f"### `{c.id}`: {c.question}", ""]
            for v in variants:
                r = by[(v, c.id)]
                lines.append(f"**{v}** ({'pass' if r.passed else 'fail'}): {r.answer.strip()[:600]}")
                if r.rule_failures:
                    lines.append(f"  - rule failures: {', '.join(r.rule_failures)}")
                if r.verdict:
                    if r.verdict.unsupported_claims:
                        lines.append(f"  - unsupported claims: {'; '.join(r.verdict.unsupported_claims)}")
                    lines.append(f"  - judge: {r.verdict.rationale}")
                lines.append("")
    return "\n".join(lines) + "\n"


def to_json(results: list[Result]) -> str:
    def enc(r: Result):
        d = asdict(r)
        d["verdict"] = r.verdict.model_dump() if r.verdict else None
        return d
    return json.dumps([enc(r) for r in results], indent=2, ensure_ascii=False)
