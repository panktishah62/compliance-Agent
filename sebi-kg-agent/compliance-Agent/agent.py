#!/usr/bin/env python3
"""
SEBI Knowledge Graph Agent
Usage:
  python agent.py circular.pdf
  python agent.py circular.pdf --method regex
  python agent.py circular.pdf --output results.json --visualise graph.png
  python agent.py circular.pdf --ground-truth eval/ground_truth/sample.json
"""

from __future__ import annotations
import argparse, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from tools.pdf_parser import PDFParser
from tools.regex_extractor import RegexExtractor
from tools.llm_extractor import LLMExtractor
from core.deduplicator import Deduplicator
from core.knowledge_graph import KnowledgeGraph
from core.reference import Reference
from eval.evaluator import Evaluator

console = Console()


class SEBIKnowledgeGraphAgent:
    def __init__(self):
        self._trace: list[dict] = []
        self._pdf_parser = PDFParser()
        self._regex_extractor = RegexExtractor()
        self._deduplicator = Deduplicator()
        self._evaluator = Evaluator()
        self._kg = KnowledgeGraph()
        self._llm_extractor = None

    def _think(self, msg):
        self._trace.append({"step":"THINK","message":msg,"ts":_ts()})
        console.print(f"  [dim cyan]→ {msg}[/dim cyan]")

    def _observe(self, msg):
        self._trace.append({"step":"OBSERVE","message":msg,"ts":_ts()})
        console.print(f"  [dim green]✓ {msg}[/dim green]")

    def _act(self, tool, msg):
        self._trace.append({"step":"ACT","tool":tool,"message":msg,"ts":_ts()})
        console.print(f"  [bold yellow]⚙ [{tool}][/bold yellow] {msg}")

    def _warn(self, msg):
        self._trace.append({"step":"WARN","message":msg,"ts":_ts()})
        console.print(f"  [bold red]⚠ {msg}[/bold red]")

    def _get_llm(self):
        if self._llm_extractor is None:
            self._llm_extractor = LLMExtractor()
        return self._llm_extractor

    def run(self, pdf_path, method="full", ground_truth=None,
            visualise_path=None, output_path=None) -> dict:
        self._trace = []
        source_name = Path(pdf_path).stem

        console.print(Panel(
            f"[bold]SEBI Knowledge Graph Agent[/bold]\n"
            f"PDF: [cyan]{pdf_path}[/cyan]  Method: [yellow]{method}[/yellow]",
            title="[bold blue]Starting Analysis[/bold blue]", border_style="blue",
        ))

        self._think(f"Analysing '{source_name}' for external document references.")
        self._act("parse_pdf", "Extracting text from PDF…")
        try:
            pages = self._pdf_parser.extract(pdf_path)
        except ValueError as exc:
            self._warn(str(exc))
            return {"error": str(exc), "references": [], "agent_trace": self._trace}
        self._observe(f"Extracted {len(pages)} pages.")

        regex_refs: list[Reference] = []
        if method in ("full", "regex"):
            self._act("extract_regex", "Running pattern-based extraction…")
            regex_refs = self._regex_extractor.extract(pages)
            self._observe(f"Regex found {len(regex_refs)} references.")
            if not regex_refs:
                self._think("Regex found nothing — LLM pass is critical.")

        llm_refs: list[Reference] = []
        if method in ("full", "llm"):
            self._think("LLM pass captures natural-language references regex misses.")
            self._act("extract_llm", "Running Gemini extraction (chunked)…")
            try:
                llm_refs = self._get_llm().extract(pages)
                self._observe(f"LLM found {len(llm_refs)} references.")
            except Exception as exc:
                self._warn(f"LLM extraction failed: {exc}")
                if method == "llm":
                    return {"error": str(exc), "references": [], "agent_trace": self._trace}

        combined = regex_refs + llm_refs
        self._act("deduplicate", f"Merging {len(combined)} raw references…")
        references = self._deduplicator.deduplicate(combined)
        self._observe(f"{len(references)} unique references (removed {len(combined)-len(references)} duplicates).")

        self._act("build_graph", "Constructing knowledge graph…")
        self._kg.build(source_name, references)
        self._observe(f"Graph: {self._kg.graph.number_of_nodes()} nodes, {self._kg.graph.number_of_edges()} edges.")

        self._act("evaluate", "Running self-evaluation…")
        eval_result = self._evaluator.evaluate(references, len(pages), method, ground_truth)
        self._observe(f"Heuristic score: {eval_result.heuristic.overall:.2%}"
                      + (f"  |  F1: {eval_result.ground_truth.f1:.2%}" if eval_result.ground_truth else ""))

        if visualise_path:
            self._act("build_graph", f"Saving graph → {visualise_path}")
            self._kg.visualise(visualise_path, title=source_name)

        result = {
            "source": source_name, "pdf_path": pdf_path, "method": method,
            "analysed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "total_pages": len(pages),
            "references": [r.to_dict() for r in references],
            "stats": _compute_stats(references),
            "graph": self._kg.to_dict(),
            "evaluation": eval_result.to_dict(),
            "agent_trace": self._trace,
        }

        _print_table(references)
        _print_eval(eval_result)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2, default=str)
            console.print(f"\n[green]Saved → {output_path}[/green]")

        return result


def _ts(): return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]

def _compute_stats(refs):
    from collections import Counter
    return {"total": len(refs), "by_type": dict(Counter(r.type for r in refs)),
            "by_relationship": dict(Counter(r.relationship for r in refs)),
            "by_source": dict(Counter(r.source for r in refs))}

def _print_table(references):
    if not references:
        console.print("\n[yellow]No references extracted.[/yellow]"); return
    table = Table(title=f"\n[bold]Extracted References[/bold] ({len(references)} total)",
                  box=box.ROUNDED, header_style="bold magenta")
    table.add_column("#", style="dim", width=4)
    table.add_column("Type", style="cyan", width=14)
    table.add_column("Ref ID / Title", width=52)
    table.add_column("Pages", style="yellow", width=14)
    table.add_column("Rel.", style="green", width=14)
    table.add_column("Src", style="dim", width=5)
    for i, ref in enumerate(references, 1):
        display = ref.ref_id[:50] + ("…" if len(ref.ref_id) > 50 else "")
        if ref.title and ref.title != ref.ref_id:
            display += f"\n[dim]{ref.title[:48]}[/dim]"
        pages_str = ", ".join(str(p) for p in ref.pages[:6]) + ("…" if len(ref.pages)>6 else "") if ref.pages else "—"
        table.add_row(str(i), ref.type.replace("_"," "), display, pages_str, ref.relationship, ref.source)
    console.print(table)

def _print_eval(er):
    if not er: return
    h = er.heuristic
    table = Table(title="\n[bold]Evaluation[/bold]", box=box.SIMPLE_HEAVY, header_style="bold blue")
    table.add_column("Dimension", width=22)
    table.add_column("Score", width=10, justify="right")
    table.add_column("Weight", width=8, justify="right")
    dims = [("Has references",h.has_references,"15%"),("Field completeness",h.field_completeness,"20%"),
            ("Dedup quality",h.dedup_quality,"15%"),("Page accuracy",h.page_accuracy,"15%"),
            ("Ref-ID format",h.ref_id_format,"10%"),("Type sanity",h.type_sanity,"10%"),
            ("Snippet quality",h.snippet_quality,"15%")]
    for name, score, weight in dims:
        c = "green" if score>=0.8 else "yellow" if score>=0.5 else "red"
        table.add_row(name, f"[{c}]{score:.0%}[/{c}]", weight)
    table.add_section()
    c = "green" if h.overall>=0.8 else "yellow" if h.overall>=0.5 else "red"
    table.add_row("[bold]Overall[/bold]", f"[bold {c}]{h.overall:.0%}[/bold {c}]", "100%")
    console.print(table)
    if er.ground_truth:
        gt = er.ground_truth
        console.print(f"\n[bold]Ground-Truth:[/bold]  Precision: [cyan]{gt.precision:.1%}[/cyan]  "
                      f"Recall: [cyan]{gt.recall:.1%}[/cyan]  F1: [bold green]{gt.f1:.1%}[/bold green]  "
                      f"(TP={gt.true_positives}, FP={gt.false_positives}, FN={gt.false_negatives})")


def main():
    p = argparse.ArgumentParser(description="SEBI Knowledge Graph Agent")
    p.add_argument("pdf")
    p.add_argument("--method", choices=["full","regex","llm"], default="full")
    p.add_argument("--output", metavar="FILE")
    p.add_argument("--visualise", metavar="FILE")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--ground-truth", metavar="FILE")
    args = p.parse_args()

    if not os.path.isfile(args.pdf):
        console.print(f"[red]File not found: {args.pdf}[/red]"); sys.exit(1)

    ground_truth = None
    if args.ground_truth:
        with open(args.ground_truth, encoding="utf-8") as fh:
            data = json.load(fh)
        ground_truth = data if isinstance(data, list) else data.get("expected_references", [])

    result = SEBIKnowledgeGraphAgent().run(
        pdf_path=args.pdf, method=args.method, ground_truth=ground_truth,
        visualise_path=args.visualise, output_path=args.output,
    )
    if "error" in result:
        console.print(f"\n[red]Error: {result['error']}[/red]"); sys.exit(1)
    console.print(f"\n[bold green]Done.[/bold green] {result['stats']['total']} references from {result['total_pages']} pages.")


if __name__ == "__main__":
    main()
