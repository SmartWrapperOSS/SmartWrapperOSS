# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Aditi Jain (SmartWrapperOSS)

"""
compare_reports.py   (installed as the `smartwrappeross-compare` command)

Run the quarter-comparison agent on your own quarterly reports. No answer
key needed: this is production mode, not a benchmark.

    python compare_reports.py q3_2025.pdf q2_2026.pdf q3_2026.pdf \
        --focus Q3FY2026 --qoq Q2FY2026 --yoy Q3FY2025 \
        --model claude-sonnet-5-5 --company "Acme Corp" --max-cost 1.00

Writes the full result (every value with its quote and page, every
comparison, drivers, cost, and the tool-call audit trail) to --out, and
prints the comparison table.

    --metrics metrics.yaml        your own metric list (same format as the
                                  `metrics:` block of a benchmark task)
    --draft-benchmark draft.yaml  also write a DRAFT benchmark from this run,
                                  for you to verify into a real test case
"""

import argparse
import json
import sys

import yaml


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare quarterly reports with the quarter-comparison agent.")
    p.add_argument("files", nargs="+", help="PDF, DOCX or TXT reports (at least two)")
    p.add_argument("--focus", required=True, help="the quarter to analyse, e.g. Q3FY2026")
    p.add_argument("--qoq", help="prior quarter for QoQ, e.g. Q2FY2026")
    p.add_argument("--yoy", help="same quarter last year for YoY, e.g. Q3FY2025")
    p.add_argument("--model", required=True, help="a model id from config.yaml")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--company", default="")
    p.add_argument("--metrics", help="YAML file with a metrics mapping (default: built-in six)")
    p.add_argument("--max-cost", type=float, default=2.00, help="stop the run at this spend, USD (default 2.00)")
    p.add_argument("--out", default="comparison.json")
    p.add_argument("--draft-benchmark", help="also write a draft benchmark YAML here")
    args = p.parse_args(argv)

    if not (args.qoq or args.yoy):
        p.error("give --qoq and/or --yoy")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    models = {m["id"]: m for m in config.get("models", [])}
    if args.model not in models:
        p.error(f"model {args.model!r} is not in {args.config}; configured: {list(models)}")
    metrics = None
    if args.metrics:
        with open(args.metrics) as f:
            loaded = yaml.safe_load(f)
        metrics = loaded.get("metrics", loaded)

    from workflows.quarter_comparison.analyze import load_documents, run_comparison, write_draft_benchmark

    docs = load_documents(args.files)
    print(f"Loaded {len(docs)} reports: " + ", ".join(f"{d.id} ({len(d.pages or [])} pages)" for d in docs))
    bases = {k: v for k, v in (("QoQ", args.qoq), ("YoY", args.yoy)) if v}
    result = run_comparison(docs, args.focus, bases, args.model, models[args.model], metrics=metrics,
                            company=args.company, max_cost_usd=args.max_cost)

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'metric':<22}{'basis':<6}{'current':>12}{'prior':>12}{'change':>12}{'% chg':>9}")
    for c in result["report"]["comparisons"]:
        pct = "" if c["pct_change"] is None else f"{c['pct_change']:+.2f}%"
        print(f"{c['metric']:<22}{c['basis']:<6}{c['current']:>12g}{c['prior']:>12g}{c['change']:>+12g}{pct:>9}")
    if result["missing_comparisons"]:
        print(f"\nNOT PRODUCED (check by hand): {', '.join(result['missing_comparisons'])}")
    print(f"\nStatus: {result['stop_reason']}   cost ${result['cost_usd']:.4f}   "
          f"{result['usage']['model_calls']} model calls")
    print(f"Full result with quotes, pages and audit trail: {args.out}")

    if args.draft_benchmark:
        write_draft_benchmark(result, docs, args.draft_benchmark, company=args.company)
        print(f"Draft benchmark written to {args.draft_benchmark}. Verify it before use (see its header).")
    return 0 if result["finished"] else 1


if __name__ == "__main__":
    sys.exit(main())
