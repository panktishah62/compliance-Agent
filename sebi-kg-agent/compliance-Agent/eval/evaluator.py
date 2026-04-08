"""Evaluation framework: heuristic scoring + ground-truth precision/recall/F1."""

from __future__ import annotations
import re
from dataclasses import dataclass, field, asdict
import jellyfish
from core.reference import Reference
from config import JARO_WINKLER_THRESHOLD

_CIRCULAR_RE = re.compile(
    r'(SEBI/|CIR/|IMD/|MRD/|LAD-NRO/|RBI/|\bAct\b|\bRegulations?\b|\bRules?\b|\bCode\b)',
    re.IGNORECASE,
)
_VALID_TYPES = {"circular","regulation","act","guideline","notification","master_circular","order","rule"}


@dataclass
class HeuristicScores:
    has_references:     float = 0.0
    field_completeness: float = 0.0
    dedup_quality:      float = 0.0
    page_accuracy:      float = 0.0
    ref_id_format:      float = 0.0
    type_sanity:        float = 0.0
    snippet_quality:    float = 0.0
    overall:            float = 0.0

    _WEIGHTS = {"has_references":0.15,"field_completeness":0.20,"dedup_quality":0.15,
                "page_accuracy":0.15,"ref_id_format":0.10,"type_sanity":0.10,"snippet_quality":0.15}

    def compute_overall(self):
        self.overall = sum(getattr(self, d) * w for d, w in self._WEIGHTS.items())

    def to_dict(self): return asdict(self)


@dataclass
class GroundTruthScores:
    precision: float = 0.0
    recall:    float = 0.0
    f1:        float = 0.0
    true_positives:  int = 0
    false_positives: int = 0
    false_negatives: int = 0

    def to_dict(self): return asdict(self)


@dataclass
class EvalResult:
    method: str
    num_references: int
    heuristic: HeuristicScores
    ground_truth: GroundTruthScores | None = None

    def to_dict(self):
        d = {"method": self.method, "num_references": self.num_references,
             "heuristic": self.heuristic.to_dict()}
        if self.ground_truth:
            d["ground_truth"] = self.ground_truth.to_dict()
        return d


class Evaluator:
    def evaluate(self, references, total_pages, method="full", ground_truth=None) -> EvalResult:
        h = self._heuristic(references, total_pages)
        gt = self._ground_truth_eval(references, ground_truth) if ground_truth else None
        return EvalResult(method=method, num_references=len(references), heuristic=h, ground_truth=gt)

    def _heuristic(self, refs, total_pages) -> HeuristicScores:
        s = HeuristicScores()
        if not refs:
            s.compute_overall()
            return s
        n = len(refs)
        s.has_references = 1.0
        s.field_completeness = sum(1 for r in refs if r.ref_id and r.title and r.title != r.ref_id and r.pages) / n
        keys = [r.ref_id.lower().strip() for r in refs]
        s.dedup_quality = max(0.0, 1.0 - ((n - len(set(keys))) / max(n, 1)) * 2)
        s.page_accuracy = sum(1 for r in refs if r.pages and all(1 <= p <= max(total_pages,1) for p in r.pages)) / n
        s.ref_id_format = sum(1 for r in refs if _CIRCULAR_RE.search(r.ref_id) or len(r.ref_id) > 10) / n
        s.type_sanity = sum(1 for r in refs if r.type in _VALID_TYPES) / n
        s.snippet_quality = sum(1 for r in refs if len(r.context.split()) >= 5) / n
        s.compute_overall()
        return s

    def _normalise(self, text):
        return re.sub(r'[\s/,.\-–—]+', ' ', text.lower()).strip()

    def _ground_truth_eval(self, refs, ground_truth) -> GroundTruthScores:
        matched_gt, tp = set(), 0
        for ref in refs:
            ref_key = self._normalise(ref.ref_id)
            scores = [jellyfish.jaro_winkler_similarity(ref_key, self._normalise(item.get("ref_id","")))
                      for item in ground_truth]
            best_score = max(scores) if scores else 0
            if best_score >= JARO_WINKLER_THRESHOLD:
                tp += 1
                matched_gt.add(scores.index(best_score))
        fp = len(refs) - tp
        fn = len(ground_truth) - len(matched_gt)
        precision = tp / max(len(refs), 1)
        recall = tp / max(len(ground_truth), 1)
        f1 = 2*precision*recall/(precision+recall) if (precision+recall) > 0 else 0.0
        return GroundTruthScores(precision=round(precision,4), recall=round(recall,4),
                                 f1=round(f1,4), true_positives=tp,
                                 false_positives=fp, false_negatives=fn)
