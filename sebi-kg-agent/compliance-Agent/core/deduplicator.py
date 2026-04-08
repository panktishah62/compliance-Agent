"""Two-pass deduplication: normalisation + Jaro-Winkler fuzzy matching."""

import jellyfish
from core.reference import Reference
from config import JARO_WINKLER_THRESHOLD


def _normalise(text: str) -> str:
    import re
    text = text.lower()
    text = re.sub(r'[\s/,.\-–—]+', ' ', text)
    return text.strip()


def _canonical_key(ref: Reference) -> str:
    if ref.type in ("circular", "notification", "order"):
        return _normalise(ref.ref_id)
    return _normalise(ref.title or ref.ref_id)


class Deduplicator:
    def deduplicate(self, references: list[Reference]) -> list[Reference]:
        if not references:
            return []

        groups: dict[str, Reference] = {}
        for ref in references:
            key = _normalise(ref.ref_id)
            if key in groups:
                groups[key] = groups[key].merge(ref)
            else:
                groups[key] = ref

        unique = list(groups.values())
        merged_flags = [False] * len(unique)
        result: list[Reference] = []

        for i, ref_a in enumerate(unique):
            if merged_flags[i]:
                continue
            current = ref_a
            key_a = _canonical_key(ref_a)
            for j in range(i + 1, len(unique)):
                if merged_flags[j]:
                    continue
                key_b = _canonical_key(unique[j])
                score = jellyfish.jaro_winkler_similarity(key_a, key_b)
                if score >= JARO_WINKLER_THRESHOLD:
                    current = current.merge(unique[j])
                    merged_flags[j] = True
            result.append(current)

        result.sort(key=lambda r: (-len(r.pages), r.ref_id.lower()))
        return result
