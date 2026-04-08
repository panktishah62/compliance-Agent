"""Reference data model for extracted document references."""

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Reference:
    ref_id: str
    title: str
    type: str
    pages: list[int] = field(default_factory=list)
    relationship: str = "references"
    context: str = ""
    source: str = ""
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Reference":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "pages" in filtered and isinstance(filtered["pages"], list):
            filtered["pages"] = sorted(set(int(p) for p in filtered["pages"] if p))
        return cls(**filtered)

    @property
    def display_id(self) -> str:
        return self.ref_id if len(self.ref_id) <= 80 else self.ref_id[:77] + "..."

    def merge(self, other: "Reference") -> "Reference":
        merged_pages = sorted(set(self.pages + other.pages))
        contexts = []
        if self.context:
            contexts.append(self.context)
        if other.context and other.context != self.context:
            contexts.append(other.context)
        merged_context = " | ".join(contexts)
        if len(merged_context) > 500:
            merged_context = merged_context[:497] + "..."
        source = "both" if self.source != other.source else self.source
        title = self.title if len(self.title) >= len(other.title) else other.title
        confidence = max(self.confidence, other.confidence)
        return Reference(
            ref_id=self.ref_id,
            title=title,
            type=self.type or other.type,
            pages=merged_pages,
            relationship=self.relationship,
            context=merged_context,
            source=source,
            confidence=confidence,
        )
