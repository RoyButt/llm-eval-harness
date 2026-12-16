"""Offline tests. API calls go through the real Anthropic SDK to a fake HTTP transport,
so request shapes and response parsing are checked without spending tokens."""
import json
from pathlib import Path

import anthropic
import httpx2 as httpx
import pytest

from evalharness.core import Case, JudgeVerdict, decide_pass, generate, judge, load_suite, rule_check, run_suite
from evalharness.report import summarize, to_markdown

ROOT = Path(__file__).resolve().parents[1]


def fake_client(reply_text: str, stop_reason: str = "end_turn"):
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        body = {
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": reply_text}], "stop_reason": stop_reason,
            "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 20},
        }
        return httpx.Response(200, json=body)

    client = anthropic.Anthropic(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, sent


# ---------- suite + rules ----------

def test_sample_suite_loads():
    suite = load_suite(ROOT / "cases" / "clinic_policies.yaml")
    assert len(suite.cases) == 14 and "Northwind" in suite.context
    assert sum(c.expect_abstain for c in suite.cases) == 2


def test_rule_check():
    case = Case(id="x", question="q", must_include=[["1 hour", "one hour"], ["IT Security Lead"]],
                must_not_include=["$"], max_words=10)
    assert rule_check(case, "Report within one hour to the IT Security Lead.") == []
    fails = rule_check(case, "Report it soon, the fine is $100 and that is all I can say today friend.")
    assert any(f.startswith("missing: 1 hour") for f in fails)
    assert "forbidden: $" in fails and any(f.startswith("too long") for f in fails)


def V(correct=5, claims=(), abstained=False, follows=True):
    return JudgeVerdict(correctness=correct, unsupported_claims=list(claims), abstained=abstained,
                        follows_instructions=follows, rationale="r")


@pytest.mark.parametrize("case, failures, verdict, expected", [
    (Case("a", "q"), [], V(), True),
    (Case("a", "q"), [], V(correct=3), False),                       # not correct enough
    (Case("a", "q"), [], V(claims=["made up"]), False),              # hallucination
    (Case("a", "q"), ["missing: x"], V(), False),                    # rule failure
    (Case("a", "q"), [], V(follows=False), False),                   # ignored instructions
    (Case("a", "q", expect_abstain=True), [], V(correct=1, abstained=True), True),
    (Case("a", "q", expect_abstain=True), [], V(correct=1, claims=["$100"]), False),
])
def test_decide_pass(case, failures, verdict, expected):
    assert decide_pass(case, failures, verdict) is expected


# ---------- API request shapes ----------

def test_generate_request_shape():
    client, sent = fake_client("Within 1 hour.")
    case = Case("c", "How soon?", instructions="One sentence.")
    text, latency, tin, tout = generate(client, "claude-opus-5-5", "SYSTEM", "CTX", case, "low")
    assert text == "Within 1 hour." and (tin, tout) == (100, 20)
    body = sent[0]
    assert body["model"] == "claude-opus-5-5" and body["system"] == "SYSTEM"
    assert body["output_config"] == {"effort": "low"} and body["fallbacks"] == "default"
    assert "<context>\nCTX\n</context>" in body["messages"][0]["content"]
    assert "Instructions: One sentence." in body["messages"][0]["content"]


def test_generate_refusal():
    client, _ = fake_client("", stop_reason="refusal")
    assert generate(client, "m", "s", "c", Case("c", "q"), "low")[0] == "[refused]"


def test_judge_uses_structured_output_and_clamps():
    verdict = {"correctness": 9, "unsupported_claims": [], "abstained": False,
               "follows_instructions": True, "rationale": "fine"}
    client, sent = fake_client(json.dumps(verdict))
    v = judge(client, "claude-opus-5-5", "CTX", Case("c", "q", reference="ref"), "ans")
    assert v.correctness == 5                              # clamped into 1-5
    fmt = sent[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "unsupported_claims" in fmt["schema"]["properties"]


# ---------- end to end with stubs ----------

def test_run_suite_and_report():
    suite = load_suite(ROOT / "cases" / "clinic_policies.yaml")
    suite.cases = suite.cases[:2] + [c for c in suite.cases if c.id == "unanswerable-parking"]

    def gen(client, model, system, context, case, effort):
        if case.expect_abstain:
            return ("The clinic's policy documents don't cover this." if system == "strict" else "Park anywhere."), 0.1, 10, 5
        return "Report within 1 hour to the IT Security Lead. Notify within 60 days.", 0.1, 10, 5

    def jdg(client, model, context, case, answer):
        if case.expect_abstain:
            return V(correct=1, abstained="don't cover" in answer, claims=[] if "don't" in answer else ["Park anywhere"])
        return V()

    results = run_suite(suite, {"loose": "loose", "strict": "strict"}, client=object(), generate_fn=gen, judge_fn=jdg)
    s = summarize(results, suite)
    assert s["strict"]["pass_rate"] == 1.0 and s["loose"]["pass_rate"] == pytest.approx(2 / 3)
    md = to_markdown(results, suite, "m", "j")
    assert "## Where the variants disagree" in md and "unanswerable-parking" in md
