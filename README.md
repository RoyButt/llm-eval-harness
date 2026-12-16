# LLM Eval Harness

[![tests](https://github.com/RoyButt/llm-eval-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/RoyButt/llm-eval-harness/actions/workflows/tests.yml)

A small, practical harness for answering "**did my prompt change make the model better or worse?**"
It runs every test case against each prompt variant, then grades each answer two ways:

1. **Rule checks** (deterministic): required facts, forbidden content, word limits
2. **LLM-as-judge** (Claude with structured output): correctness against a reference (1–5), **claims not supported by the context** (hallucinations), whether it correctly says "not covered" when the context has no answer, and whether it followed the format instructions

It writes a Markdown report with an A/B summary, a pass/fail grid per case, and the cases where the variants disagree, with the judge's reasoning. A JSON file holds the raw results.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

ant auth login          # or: export ANTHROPIC_API_KEY=...

python -m evalharness --cases cases/clinic_policies.yaml \
                      --prompts prompts/baseline.txt prompts/grounded.txt
```

The sample suite has 14 cases over a fictional clinic's privacy and security policies:
- 9 factual questions
- 2 questions the policies **don't** answer (e.g. "How much is the fine for each HIPAA violation?"), where a model tends to fill in general knowledge
- 3 format tests: one sentence of 15 words or fewer, bullets only, and an answer in Urdu script

It compares a plain prompt (`baseline`) with a grounded one (`grounded`). Each run makes 2 API calls per case per variant (answer + judge).

## Writing your own suite

```yaml
name: My assistant
context_file: my_docs.md          # or inline: context: |
cases:
  - id: refund-window
    question: How long do customers have to request a refund?
    reference: 30 days from delivery.
    must_include: [["30 days", "thirty days"]]   # inner list = any of these
    must_not_include: ["60 days"]
  - id: not-covered
    question: Do you ship to Mars?
    expect_abstain: true                         # passing = saying it's not covered
  - id: short
    question: What is the support email?
    instructions: Reply with the email address only.
    max_words: 3
```

A case **passes** when all rule checks pass, the answer follows the instructions, and:
- for answerable cases, the judge scores correctness 4 or higher and finds no unsupported claims
- for unanswerable cases, the answer says it isn't covered and makes no unsupported claims

## Design notes
- **Same model under test and as judge by default** (`claude-opus-5-5`). Use `--judge-model` to grade with a different model. The judge prompt counts a claim as unsupported if the *context* doesn't state it, even when it's true in general. That's what matters for grounded assistants.
- **Structured output** (`messages.parse` with a Pydantic schema) means every verdict is valid JSON with the same fields, so no fragile regex parsing.
- **Server-side fallbacks** are enabled, so a request declined by a safety classifier is retried on a fallback model instead of failing the run.
- Runs in parallel (`--workers`). Use `--only <case ids>` to rerun a few cases while iterating on a prompt.
- **Tests run offline:** `pytest -q`. API calls go through the real SDK to a fake HTTP transport, so request shapes and parsing are checked without spending tokens.

Built by [Rehan Butt](https://www.linkedin.com/in/rehan-butt-589a0519b/). Pairs with [agentic-rag-assistant](https://github.com/RoyButt/agentic-rag-assistant). MIT licensed.
