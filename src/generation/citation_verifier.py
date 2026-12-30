"""Turn untrusted model output into cited claims, keeping only what can be checked.

A claim survives if at least one quote is found in the retrieved text and every number in the
claim also appears there. This does not prove that the quote supports the claim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.generation.prompts import label
from src.ingestion.chunker import split_sentences
from src.schemas import (
    Chunk,
    Citation,
    Claim,
    Conflict,
    LLMAnswer,
    LLMClaim,
    RetrievedPassage,
    normalize_text,
)

MIN_QUOTE_CHARS = 15
# Differences a model introduces when copying: quote marks, dashes and minus signs.
LOOKALIKES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "−": "-"})
SOURCE_LABEL = re.compile(r"\s*[\[(]\s*E\d+(?:\s*,\s*E\d+)*\s*[\])]")
PAGE_MARKER = re.compile(r"\s*\[[^\[\]]*,\s*pp?\.\s*\d+[^\[\]]*\]")
NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
# Names that contain digits ("GPT-3", "WikiText-2", "175B", "P100") are checked as whole tokens.
IDENTIFIER = re.compile(r"\b(?:[A-Za-z]+-?\d+[A-Za-z]*|\d+[A-Za-z]+)\b")
NUMBER_WORDS = dict(
    zip(
        "one two three four five six seven eight nine ten eleven twelve".split(),
        map(str, range(1, 13)),
        strict=True,
    )
)


@dataclass
class Verification:
    claims: list[Claim] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    dropped: int = 0


def _canonical(text: str) -> tuple[str, list[int]]:
    """Lower-cased comparison form, with each character's position in the original."""
    characters: list[str] = []
    positions: list[int] = []
    for position, character in enumerate(text):
        for folded in character.translate(LOOKALIKES).lower():
            characters.append(folded)
            positions.append(position)
    return "".join(characters), positions


def locate_quote(quote: str, chunk_text: str) -> str | None:
    """Return the chunk's own wording for a quote, or None if it is not there."""
    source = normalize_text(chunk_text)
    haystack, positions = _canonical(source)
    needle, _ = _canonical(normalize_text(quote))
    needle = needle.strip(" .\"'")
    if len(needle) < MIN_QUOTE_CHARS:
        return None
    start = haystack.find(needle)
    if start < 0:
        return None
    return source[positions[start] : positions[start + len(needle) - 1] + 1]


def _numbers(text: str) -> set[str]:
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize_text(text))
    return {n.lstrip("+") for n in NUMBER.findall(cleaned.translate(LOOKALIKES))}


def _split_numbers(text: str) -> tuple[set[str], set[str]]:
    """Plain quantities in the text, and the digit-bearing names (lower-cased) it mentions."""
    normalized = normalize_text(text)
    names = {m.lower() for m in IDENTIFIER.findall(normalized)}
    return _numbers(IDENTIFIER.sub(" ", normalized)), names


def _available_numbers(texts: list[str]) -> set[str]:
    joined = " ".join(texts)
    words = re.findall(r"[a-z]+", joined.lower())
    return _split_numbers(joined)[0] | {NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS}


def _verify_claim(
    draft: LLMClaim, by_label: dict[str, Chunk], question: str, problems: list[str]
) -> Claim | None:
    text = PAGE_MARKER.sub("", SOURCE_LABEL.sub("", draft.text)).strip()
    if len(split_sentences(text)) > 1:
        problems.append("Use one sentence per claim, with its own exact evidence.")
        return None
    citations: list[Citation] = []
    sources: dict[str, Chunk] = {}
    for evidence in draft.evidence:
        named = by_label.get(evidence.source_id.strip().strip("[]").upper())
        # A wrong label is harmless if the quote exists elsewhere: cite where it really is.
        order = ([named] if named else []) + [c for c in by_label.values() if c is not named]
        parts = [p for p in re.split(r"\.\.\.|…", evidence.quote) if p.strip()]
        for chunk in order:
            snippets = [locate_quote(part, chunk.text) for part in parts]
            if parts and all(snippets):
                citations += [
                    Citation(
                        chunk_id=chunk.chunk_id,
                        paper_id=chunk.paper_id,
                        paper_title=chunk.paper_title,
                        page_number=chunk.page_number,
                        snippet=snippet,
                    )
                    for snippet in snippets
                    if snippet and len(snippet.strip()) >= 10
                ]
                sources[chunk.chunk_id] = chunk
                break

    # A numeric claim must be backed by quotes that contain its numbers. Quotes sharing no number
    # with the claim are dropped, so a table row cannot vouch for a figure that sits elsewhere.
    plain, names = _split_numbers(text)
    if plain:
        citations = [c for c in citations if _available_numbers([c.snippet]) & plain]
    if not text or not citations:
        problems.append(f"No exact quote containing the claim's facts was found for: {draft.text}")
        return None
    cited = [sources[c.chunk_id] for c in citations]
    context = " ".join(f"{c.paper_title} {c.text}" for c in cited)
    unsupported = plain - _available_numbers([c.snippet for c in citations])
    pool = normalize_text(f"{context} {question}").translate(LOOKALIKES).lower()
    unknown_names = {n for n in names if n not in IDENTIFIER.findall(pool)}
    if unsupported or unknown_names:
        invented = sorted(unsupported | unknown_names)
        problems.append(f"{invented} are not in the cited text: {draft.text}")
        return None
    try:
        return Claim(text=text, citations=citations)
    except ValueError:
        problems.append("Remove embedded citation markers from the claim.")
        return None


def verify(answer: LLMAnswer, passages: list[RetrievedPassage], question: str = "") -> Verification:
    by_label = {label(i): p.chunk for i, p in enumerate(passages)}
    result = Verification()

    def check(draft: LLMClaim) -> Claim | None:
        claim = _verify_claim(draft, by_label, question, result.problems)
        if claim is None:
            result.dropped += 1
        return claim

    loose: list[Claim] = []
    for conflict in answer.conflicts:
        positions = [c for c in map(check, conflict.positions) if c]
        if len(positions) >= 2 and len({c.paper_id for p in positions for c in p.citations}) >= 2:
            result.conflicts.append(Conflict(topic=conflict.topic or "this question", positions=positions))
        else:
            loose += positions  # one paper cannot conflict with itself here

    in_conflicts = {p.text for c in result.conflicts for p in c.positions}
    seen: set[str] = set()
    for claim in [*(c for c in map(check, answer.claims) if c), *loose]:
        if claim.text not in in_conflicts and claim.text not in seen:
            seen.add(claim.text)
            result.claims.append(claim)
    return result
