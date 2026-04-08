#!/usr/bin/env python3
"""Evaluation runner: shows improvement across regex → llm → full methods."""

from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.table import Table
from rich import box

from tools.pdf_parser import PDFParser
from tools.regex_extractor import RegexExtractor
from tools.llm_extractor import LLMExtractor
from core.deduplicator import Deduplicator
from eval.evaluator import Evaluator, EvalResult

console = Console()


def _run_regex(pages, evaluator, total_pages, ground_truth):
    refs = Deduplicator().deduplicate(RegexExtractor().extract(pages))
    return evaluator.evaluate(refs, total_pages, method="regex", ground_truth=ground_truth)

def _run_llm(pages, evaluator, total_pages, ground_truth):
    refs = Deduplicator().deduplicate(LLMExtractor().extract(pages))
    return evaluator.evaluate(refs, total_pages, method="llm", ground_truth=ground_truth)

def _run_full(pages, evaluator, total_pages, ground_truth):
    refs = Deduplicator().deduplicate(RegexExtractor().extract(pages) + LLMExtractor().extract(pages))
    return evaluator.evaluate(refs, total_pages, method="full (regex+llm)", ground_truth=ground_truth)


def _colour(s): return "green" if s >= 0.80 else "yellow" if s >= 0.50 else "red"


def _print_comparison(results: list[EvalResult], has_gt: bool):
    table = Table(title="\n[bold]Method Comparison — Improvement Across Iterations[/bold]",
                  box=box.DOUBLE_EDGE, header_style="bold white on dark_blue", show_lines=True)
    table.add_column("Method", style="bold", width=18)
    table.add_column("# Refs", justify="right", width=7)
    table.add_column("Completeness", justify="right", width=13)
    table.add_column("Dedup", justify="right", width=7)
    table.add_column("Pages", justify="right", width=7)
    table.add_column("Snippets", justify="right", width=9)
    table.add_column("Heuristic", justify="right", width=12)
    if has_gt:
        table.add_column("Precision", justify="right", width=10)
        table.add_column("Recall", justify="right", width=9)
        table.add_column("F1", justify="right", width=9)

    baseline = None
    for r in results:
        h = r.heuristic
        delta = ""
        if baseline is not None:
            diff = h.overall - baseline
            sign = "+" if diff >= 0 else ""
            col = "green" if diff >= 0 else "red"
            delta = f" ([{col}]{sign}{diff:.1%}[/{col}])"
        else:
            baseline = h.overall
        row = [
            r.method, str(r.num_references),
            f"[{_colour(h.field_completeness)}]{h.field_completeness:.0%}[/{_colour(h.field_completeness)}]",
            f"[{_colour(h.dedup_quality)}]{h.dedup_quality:.0%}[/{_colour(h.dedup_quality)}]",
            f"[{_colour(h.page_accuracy)}]{h.page_accuracy:.0%}[/{_colour(h.page_accuracy)}]",
            f"[{_colour(h.snippet_quality)}]{h.snippet_quality:.0%}[/{_colour(h.snippet_quality)}]",
            f"[bold {_colour(h.overall)}]{h.overall:.1%}[/bold {_colour(h.overall)}]{delta}",
        ]
        if has_gt and r.ground_truth:
            gt = r.ground_truth
            row += [f"[{_colour(gt.precision)}]{gt.precision:.1%}[/{_colour(gt.precision)}]",
                    f"[{_colour(gt.recall)}]{gt.recall:.1%}[/{_colour(gt.recall)}]",
                    f"[bold {_colour(gt.f1)}]{gt.f1:.1%}[/bold {_colour(gt.f1)}]"]
        table.add_row(*row)
    console.print(table)

    if len(results) >= 2:
        delta = results[-1].heuristic.overall - results[0].heuristic.overall
        sign = "+" if delta >= 0 else ""
        col = "green" if delta >= 0 else "red"
        console.print(f"\n[bold]Improvement:[/bold] {results[0].method} → {results[-1].method}: "
                      f"[bold {col}]{sign}{delta:.1%}[/bold {col}] heuristic score")
        if has_gt and results[0].ground_truth and results[-1].ground_truth:
            f1d = results[-1].ground_truth.f1 - results[0].ground_truth.f1
            sign = "+" if f1d >= 0 else ""
            col = "green" if f1d >= 0 else "red"
            console.print(f"[bold]F1 improvement:[/bold] [{col}]{sign}{f1d:.1%}[/{col}]")


def main():
    parser = argparse.ArgumentParser(description="Compare extraction methods.")
    parser.add_argument("pdf")
    parser.add_argument("--ground-truth", metavar="FILE")
    parser.add_argument("--save-report", metavar="FILE")
    parser.add_argument("--methods", nargs="+", choices=["regex","llm","full"],
                        default=["regex","llm","full"])
    args = parser.parse_args()

    if not os.path.isfile(args.pdf):
        console.print(f"[red]File not found: {args.pdf}[/red]"); sys.exit(1)

    ground_truth = None
    if args.ground_truth:
        with open(args.ground_truth, encoding="utf-8") as fh:
            data = json.load(fh)
        ground_truth = data if isinstance(data, list) else data.get("expected_references", [])

    pages = PDFParser().extract(args.pdf)
    console.print(f"[green]Loaded {len(pages)} pages.[/green]\n")

    evaluator = Evaluator()
    runners = {"regex": _run_regex, "llm": _run_llm, "full": _run_full}
    results = []
    for method in args.methods:
        console.print(f"[bold yellow]Running:[/bold yellow] {method} …")
        try:
            r = runners[method](pages, evaluator, len(pages), ground_truth)
            results.append(r)
            console.print(f"  ↳ {r.num_references} refs | heuristic={r.heuristic.overall:.1%}"
                          + (f" | F1={r.ground_truth.f1:.1%}" if r.ground_truth else ""))
        except Exception as exc:
            console.print(f"  [red]Failed: {exc}[/red]")

    if results:
        _print_comparison(results, has_gt=ground_truth is not None)

    if args.save_report and results:
        Path(args.save_report).parent.mkdir(parents=True, exist_ok=True)
        with open(args.save_report, "w") as fh:
            json.dump({"pdf": args.pdf, "generated_at": datetime.utcnow().isoformat()+"Z",
                       "results": [r.to_dict() for r in results]}, fh, indent=2)
        console.print(f"\n[green]Report saved → {args.save_report}[/green]")


if __name__ == "__main__":
    main()
