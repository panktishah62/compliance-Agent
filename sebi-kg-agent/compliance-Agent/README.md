# SEBI Knowledge Graph Agent

An AI agent that reads SEBI circular PDFs and extracts cross-references to other documents—titles, page numbers, relationship types, and context snippets—then builds a knowledge graph of those references.

## How it works

```text
PDF
│
├─ [PDF parser]        Text per page (pdfplumber); HTML mis-saved as .pdf is detected
├─ [Regex extractor]   Pattern-based SEBI-oriented rules (circulars, Acts, regulations…)
├─ [LLM extractor]     Gemini on overlapping 3-page chunks for prose references
├─ [Deduplicator]      Normalisation + Jaro–Winkler fuzzy merge
├─ [Graph builder]     NetworkX directed graph (documents → relationship edges)
└─ [Evaluator]         Heuristic score plus optional precision / recall / F1 vs ground truth
```

## Requirements

- Python 3.11+ recommended (3.12 supported)
- A [Gemini API key](https://aistudio.google.com/apikey) for `--method full` or `--method llm` (regex-only mode does not need it)

## Setup

From the directory that contains `agent.py` (this folder):

```bash
cd compliance-Agent   # or: cd sebi-kg-agent/compliance-Agent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### API key

Create a `.env` file 
```env
GEMINI_API_KEY=your_key_here
```

`GOOGLE_API_KEY` is also accepted. Env files are loaded from **this package directory**, not from your shell’s current working directory, so running `python agent.py …` from another folder still picks up the key.

## Get a sample PDF

SEBI publishes circulars as PDFs on [sebi.gov.in](https://www.sebi.gov.in/) (Legal → Circulars). Example download:

```bash
curl -L "https://www.sebi.gov.in/sebi_data/attachdocs/nov-2023/1699435223553.pdf" -o circular.pdf
```

Use any path to a real binary PDF (`%PDF-` header). Files that are HTML saved with a `.pdf` name are supported as a single-page text fallback but will not have true page boundaries.

## Usage

### Main agent (`agent.py`)

```bash
# Regex + LLM (default)
python agent.py circular.pdf

# Write JSON result and graph image
python agent.py circular.pdf --output results/output.json --visualise results/graph.png

# Regex only (no API key)
python agent.py circular.pdf --method regex

# LLM only
python agent.py circular.pdf --method llm

# Optional ground-truth evaluation (JSON list or object with `expected_references`)
python agent.py circular.pdf --ground-truth eval/ground_truth/sample.json
```


### Method comparison (`eval/run_eval.py`)

Runs regex, LLM, and/or full pipeline on the same parsed pages and prints a comparison table.

```bash
python eval/run_eval.py circular.pdf

python eval/run_eval.py circular.pdf \
  --ground-truth eval/ground_truth/sample.json \
  --save-report eval/results/report.json

python eval/run_eval.py circular.pdf --methods regex full
```

## Example console output

```text
╭─ Starting Analysis ─────────────────╮
│ SEBI Knowledge Graph Agent          │
│ PDF: circular.pdf  Method: full     │
╰─────────────────────────────────────╯
  → Analysing 'circular' for external document references.
  ⚙ [parse_pdf] Extracting text from PDF…
  ✓ Extracted 8 pages.
  ⚙ [extract_regex] Running pattern-based extraction…
  ✓ Regex found 5 references.
  ⚙ [extract_llm] Running Gemini extraction (chunked)…
  ✓ LLM found 9 references.
  ⚙ [deduplicate] Merging 14 raw references…
  ✓ 11 unique references (removed 3 duplicates).
  ⚙ [build_graph] Constructing knowledge graph…
  ✓ Graph: 12 nodes, 11 edges.
```

## Project layout

```text
compliance-Agent/
├── agent.py              # CLI entrypoint
├── config.py             # Env loading, model and chunk settings
├── requirements.txt
├── .env.example
├── core/                 # Reference model, graph, deduplication
├── tools/                # PDF/HTML text, regex, Gemini extraction
└── eval/                 # Heuristics, run_eval, ground_truth samples
```

## Limitations

- **Scanned PDFs** with no embedded text: extraction may be empty; OCR is not included.
- **LLM output** depends on model behaviour; always validate critical citations against the source PDF.
