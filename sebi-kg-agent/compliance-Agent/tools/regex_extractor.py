"""Pattern-based reference extraction for SEBI documents."""

import re
from core.reference import Reference
from tools.pdf_parser import PageText

CIRCULAR_PATTERNS = [
    r'SEBI/HO/[\w/.-]+\d{4}/\d+',
    r'CIR/[\w/.-]+\d{4}(?:/\d+)?',
    r'IMD/[\w/.-]+\d{4}',
    r'MRD/[\w/.-]+\d{4}',
    r'(?:circular\s+)?(?:no\.?\s*)?SEBI/[\w/.-]+\d{4}/\d+',
    r'LAD-NRO/[\w/.-]+\d{4}/[\d/]+',
    r'SEBI/[\w/.-]+/CIR/\d{4}/\d+',
]

ACT_PATTERNS = [
    (r'(?:the\s+)?Securities\s+and\s+Exchange\s+Board\s+of\s+India\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Securities\s+Contracts?\s*\(Regulation\)\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Companies\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Prevention\s+of\s+Money\s+Laundering\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Foreign\s+Exchange\s+Management\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Income[\s-]?Tax\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Depositories\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Indian\s+Stamp\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Insolvency\s+and\s+Bankruptcy\s+Code,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Arbitration\s+and\s+Conciliation\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Payment\s+and\s+Settlement\s+Systems?\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Indian\s+Contract\s+Act,?\s*\d{4}', 'act'),
    (r'(?:the\s+)?Information\s+Technology\s+Act,?\s*\d{4}', 'act'),
]

REGULATION_PATTERNS = [
    (r'SEBI\s*\([^)]{5,80}\)\s*Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:LODR|Listing\s+Obligations\s+and\s+Disclosure\s+Requirements)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:ICDR|Issue\s+of\s+Capital\s+and\s+Disclosure\s+Requirements)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:SAST|Substantial\s+Acquisition\s+of\s+Shares\s+and\s+Takeovers?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:PIT|Prohibition\s+of\s+Insider\s+Trading)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:AIF|Alternative\s+Investment\s+Funds?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Mutual\s+Funds?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Buyback\s+of\s+Securities)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Stock\s+Brokers?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Merchant\s+Bankers?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Portfolio\s+Managers?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Credit\s+Rating\s+Agencies)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Foreign\s+Portfolio\s+Investors?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Real\s+Estate\s+Investment\s+Trusts?|REITs?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Infrastructure\s+Investment\s+Trusts?|InvITs?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Research\s+Analysts?)\s+Regulations?,?\s*\d{4}', 'regulation'),
    (r'(?:the\s+)?(?:Investment\s+Advisers?)\s+Regulations?,?\s*\d{4}', 'regulation'),
]

NOTIFICATION_PATTERNS = [
    (r'(?:Gazette\s+)?[Nn]otification\s+[Nn]o\.?\s*[\w/.()-]+\d{4}[\w/.()-]*', 'notification'),
    (r'S\.?O\.?\s+\d+\s*\(E\)', 'notification'),
    (r'G\.?S\.?R\.?\s+\d+\s*\(E\)', 'notification'),
]

MASTER_CIRCULAR_PATTERNS = [
    (r'[Mm]aster\s+[Cc]ircular\s+(?:on|for|dated|no\.?)[\w\s,.-]{5,80}', 'master_circular'),
    (r'[Mm]aster\s+[Dd]irection\s+(?:on|for|dated|no\.?)[\w\s,.-]{5,80}', 'guideline'),
]

RBI_PATTERNS = [
    (r'RBI/[\w/.-]+\d{4}[\w/.-]*', 'circular'),
    (r'(?:RBI|Reserve\s+Bank)\s+(?:circular|direction|notification)\s+(?:no\.?\s*)?[\w/.-]+', 'circular'),
]


def _get_context(text: str, match_start: int, match_end: int, window: int = 100) -> str:
    ctx_start = max(0, match_start - window)
    ctx_end = min(len(text), match_end + window)
    return re.sub(r'\s+', ' ', text[ctx_start:ctx_end].strip())


def _classify_relationship(context: str) -> str:
    ctx_lower = context.lower()
    if any(w in ctx_lower for w in ("amend", "modified", "substitut")):
        return "amends"
    if any(w in ctx_lower for w in ("supersed", "replac", "rescind", "repeal")):
        return "supersedes"
    if any(w in ctx_lower for w in ("implement", "give effect", "operationali")):
        return "implements"
    if any(w in ctx_lower for w in ("clarif", "interpret")):
        return "clarifies"
    if any(w in ctx_lower for w in ("pursuant", "in terms of", "in accordance", "under")):
        return "pursuant_to"
    return "references"


class RegexExtractor:
    def extract(self, pages: list[PageText]) -> list[Reference]:
        references = []
        seen = set()

        def _add(ref_id, ref_type, page, match_start, match_end, text):
            norm = ref_id.lower()
            if norm in seen:
                for r in references:
                    if r.ref_id.lower() == norm:
                        if page.page_number not in r.pages:
                            r.pages.append(page.page_number)
                            r.pages.sort()
                        break
                return
            seen.add(norm)
            ctx = _get_context(text, match_start, match_end)
            references.append(Reference(
                ref_id=ref_id, title=ref_id, type=ref_type,
                pages=[page.page_number],
                relationship=_classify_relationship(ctx),
                context=ctx, source="regex",
            ))

        for page in pages:
            if not page.text:
                continue
            for pattern in CIRCULAR_PATTERNS:
                for m in re.finditer(pattern, page.text, re.IGNORECASE):
                    _add(m.group(0).strip(), "circular", page, m.start(), m.end(), page.text)
            for pattern, ref_type in ACT_PATTERNS:
                for m in re.finditer(pattern, page.text, re.IGNORECASE):
                    _add(re.sub(r'\s+', ' ', m.group(0).strip()), ref_type, page, m.start(), m.end(), page.text)
            for pattern, ref_type in REGULATION_PATTERNS:
                for m in re.finditer(pattern, page.text):
                    _add(re.sub(r'\s+', ' ', m.group(0).strip()), ref_type, page, m.start(), m.end(), page.text)
            for pattern, ref_type in NOTIFICATION_PATTERNS:
                for m in re.finditer(pattern, page.text):
                    _add(re.sub(r'\s+', ' ', m.group(0).strip()), ref_type, page, m.start(), m.end(), page.text)
            for pattern, ref_type in MASTER_CIRCULAR_PATTERNS:
                for m in re.finditer(pattern, page.text):
                    _add(re.sub(r'\s+', ' ', m.group(0).strip()), ref_type, page, m.start(), m.end(), page.text)
            for pattern, ref_type in RBI_PATTERNS:
                for m in re.finditer(pattern, page.text, re.IGNORECASE):
                    _add(re.sub(r'\s+', ' ', m.group(0).strip()), ref_type, page, m.start(), m.end(), page.text)

        return references
