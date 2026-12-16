"""Load cases, generate answers for each prompt variant, and grade them.

Grading has two layers:
1. Rule checks (deterministic): required facts, forbidden phrases, word limit.
2. LLM-as-judge (Claude with structured output): correctness against a reference,
   claims not supported by the context (hallucinations), abstention and instruction-following.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import anthropic
import yaml
from pydantic import BaseModel, Field

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}


# ---------- data ----------

@dataclass
class Case:
    id: str
    question: str
    reference: str = ""
    must_include: list[list[str]] = field(default_factory=list)   # each inner list = any-of synonyms
    must_not_include: list[str] = field(default_factory=list)
    max_words: int | None = None
    expect_abstain: bool = False                                  # the context does not answer it
    instructions: str = ""                                        # extra format rule given to the model


@dataclass
class Suite:
    name: str
    context: str
    cases: list[Case]


def load_suite(path: str | Path) -> Suite:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    context = data.get("context", "")
    if "context_file" in data:
        context = (path.parent / data["context_file"]).read_text(encoding="utf-8")
    cases = []
    for raw in data["cases"]:
        raw = dict(raw)
        raw["must_include"] = [g if isinstance(g, list) else [g] for g in raw.get("must_include", [])]
        cases.append(Case(**raw))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Case ids must be unique")
    return Suite(data.get("name", path.stem), context, cases)


class JudgeVerdict(BaseModel):
    correctness: int = Field(description="1-5: how well the answer matches the reference answer. 5 = fully correct and complete.")
    unsupported_claims: list[str] = Field(description="Factual claims in the answer that the context does not support. Empty if none.")
    abstained: bool = Field(description="True if the answer says the information is not available instead of answering.")
    follows_instructions: bool = Field(description="True if the answer obeys the format instructions given with the question.")
    rationale: str = Field(description="One or two sentences explaining the scores.")


@dataclass
class Result:
    variant: str
    case_id: str
    answer: str
    rule_failures: list[str]
    verdict: JudgeVerdict | None
    passed: bool
    latency_s: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


# ---------- rule checks ----------

def rule_check(case: Case, answer: str) -> list[str]:
    text = answer.lower()
    failures = []
    for group in case.must_include:
        if not any(term.lower() in text for term in group):
            failures.append(f"missing: {' / '.join(group)}")
    for term in case.must_not_include:
        if term.lower() in text:
            failures.append(f"forbidden: {term}")
    if case.max_words is not None:
        words = len(re.findall(r"\b\w+\b", answer))
        if words > case.max_words:
            failures.append(f"too long: {words} words > {case.max_words}")
    return failures


def decide_pass(case: Case, rule_failures: list[str], v: JudgeVerdict | None) -> bool:
    if v is None or rule_failures or not v.follows_instructions:
        return False
    if case.expect_abstain:
        return v.abstained and not v.unsupported_claims
    return (not v.abstained) and v.correctness >= 4 and not v.unsupported_claims


# ---------- model calls ----------

def user_message(context: str, case: Case) -> str:
    msg = f"<context>\n{context}\n</context>\n\nQuestion: {case.question}"
    if case.instructions:
        msg += f"\n\nInstructions: {case.instructions}"
    return msg


def generate(client, model: str, system_prompt: str, context: str, case: Case, effort: str):
    start = time.perf_counter()
    resp = client.beta.messages.create(
        model=model, max_tokens=4000, system=system_prompt,
        messages=[{"role": "user", "content": user_message(context, case)}],
        output_config={"effort": effort}, **FALLBACK,
    )
    latency = time.perf_counter() - start
    if resp.stop_reason == "refusal":
        text = "[refused]"
    else:
        text = "\n".join(b.text for b in resp.content if b.type == "text").strip()
    return text, latency, resp.usage.input_tokens, resp.usage.output_tokens


JUDGE_SYSTEM = """You are a strict evaluator of answers produced by an AI assistant.
You get the context the assistant was given, the question, any format instructions, a reference answer, and the assistant's answer.
Judge only against the context and the reference. A claim counts as unsupported if the context does not state it, even if it is true in general.
Paraphrases of the reference are fine. Do not reward length."""


def judge(client, model: str, context: str, case: Case, answer: str) -> JudgeVerdict:
    reference = case.reference or ("(The context does not contain this information; the ideal answer says so.)"
                                   if case.expect_abstain else "(no reference given)")
    prompt = (f"<context>\n{context}\n</context>\n\n<question>{case.question}</question>\n"
              f"<format_instructions>{case.instructions or 'none'}</format_instructions>\n"
              f"<reference_answer>{reference}</reference_answer>\n<assistant_answer>{answer}</assistant_answer>")
    resp = client.beta.messages.parse(
        model=model, max_tokens=4000, system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_format=JudgeVerdict, **FALLBACK,
    )
    if resp.parsed_output is None:
        raise RuntimeError(f"judge returned no verdict (stop_reason={resp.stop_reason})")
    v = resp.parsed_output
    v.correctness = max(1, min(5, v.correctness))
    return v


# ---------- run ----------

def run_suite(suite: Suite, variants: dict[str, str], model: str = DEFAULT_MODEL, judge_model: str | None = None,
              effort: str = "medium", workers: int = 4, client=None, generate_fn=generate, judge_fn=judge,
              on_result=None) -> list[Result]:
    client = client or anthropic.Anthropic()
    judge_model = judge_model or model

    def one(variant: str, case: Case) -> Result:
        try:
            answer, latency, tin, tout = generate_fn(client, model, variants[variant], suite.context, case, effort)
            failures = rule_check(case, answer)
            verdict = judge_fn(client, judge_model, suite.context, case, answer)
            r = Result(variant, case.id, answer, failures, verdict, decide_pass(case, failures, verdict), latency, tin, tout)
        except anthropic.APIError as e:
            r = Result(variant, case.id, "", [], None, False, 0.0, 0, 0, error=str(e))
        if on_result:
            on_result(r)
        return r

    jobs = [(v, c) for v in variants for c in suite.cases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda j: one(*j), jobs))
