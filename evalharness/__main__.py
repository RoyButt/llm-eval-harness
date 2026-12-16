"""python -m evalharness --cases cases/clinic_policies.yaml --prompts prompts/baseline.txt prompts/grounded.txt"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import anthropic

from .core import DEFAULT_MODEL, load_suite, run_suite
from .report import summarize, to_json, to_markdown


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalharness", description="Compare prompt variants on a test suite with rule checks + LLM-as-judge.")
    p.add_argument("--cases", required=True, help="YAML test suite")
    p.add_argument("--prompts", nargs="+", required=True, help="One or more system-prompt files; each is a variant")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--judge-model", default=None, help="Defaults to --model")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="reports")
    p.add_argument("--only", nargs="*", help="Run only these case ids")
    args = p.parse_args(argv)

    suite = load_suite(args.cases)
    if args.only:
        suite.cases = [c for c in suite.cases if c.id in set(args.only)]
    variants = {Path(f).stem: Path(f).read_text(encoding="utf-8").strip() for f in args.prompts}
    total = len(suite.cases) * len(variants)
    print(f"{suite.name}: {len(suite.cases)} cases × {len(variants)} variants = {total} runs "
          f"({2 * total} API calls incl. judging)", file=sys.stderr)

    done = 0

    def progress(r):
        nonlocal done
        done += 1
        mark = "error" if r.error else ("pass" if r.passed else "FAIL")
        print(f"  [{done}/{total}] {r.variant:>12} {r.case_id:<28} {mark}", file=sys.stderr)

    try:
        results = run_suite(suite, variants, model=args.model, judge_model=args.judge_model,
                            effort=args.effort, workers=args.workers, on_result=progress)
    except anthropic.AuthenticationError:
        sys.exit("Not signed in. Run `ant auth login` or set ANTHROPIC_API_KEY.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    judge_model = args.judge_model or args.model
    (out / f"report-{stamp}.md").write_text(to_markdown(results, suite, args.model, judge_model), encoding="utf-8")
    (out / f"results-{stamp}.json").write_text(to_json(results), encoding="utf-8")

    for variant, s in summarize(results, suite).items():
        print(f"{variant:>12}: pass {s['pass_rate']:.0%}  hallucination "
              f"{(s['hallucination_rate'] or 0):.0%}  errors {s['errors']}")
    print(f"\nReport: {out / f'report-{stamp}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
