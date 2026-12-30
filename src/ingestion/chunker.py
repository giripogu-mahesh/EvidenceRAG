"""Sentence-aware chunking with overlap. A chunk never crosses a page or section."""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import groupby

from src.ingestion.cleaner import Paragraph
from src.ingestion.metadata import PaperMetadata
from src.schemas import Chunk

TokenCounter = Callable[[str], int]
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|et al|Figs?|Eqs?|Sec|Tab|vs|cf|approx|resp)\.$")


def huggingface_token_counter(model_name: str) -> TokenCounter:
    """Count tokens with the embedding model's own tokenizer (downloads on first use)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False, verbose=False))


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for part in SENTENCE_END.split(text):
        if sentences and ABBREVIATION.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        elif part:
            sentences.append(part)
    return sentences


class Chunker:
    def __init__(
        self,
        count_tokens: TokenCounter,
        max_tokens: int = 350,
        overlap_tokens: int = 60,
        min_tokens: int = 8,
    ) -> None:
        if not 0 <= overlap_tokens < max_tokens:
            raise ValueError("overlap_tokens must be between 0 and max_tokens")
        self.count = count_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens

    def _units(self, text: str) -> list[str]:
        """Sentences, with any oversized sentence cut at word boundaries."""
        units: list[str] = []
        for sentence in split_sentences(text):
            if self.count(sentence) <= self.max_tokens:
                units.append(sentence)
                continue
            piece: list[str] = []
            for word in sentence.split():
                if piece and self.count(" ".join([*piece, word])) > self.max_tokens:
                    units.append(" ".join(piece))
                    piece = []
                piece.append(word)
            units.append(" ".join(piece))
        return units

    def _overlap(self, units: list[str]) -> list[str]:
        """Trailing sentences within budget, or trailing words if the last one is too long."""
        kept: list[str] = []
        for unit in reversed(units):
            if self.count(" ".join([unit, *kept])) > self.overlap_tokens:
                break
            kept.insert(0, unit)
        if kept or not self.overlap_tokens:
            return kept
        words: list[str] = []
        for word in reversed(units[-1].split()):
            if self.count(" ".join([word, *words])) > self.overlap_tokens:
                break
            words.insert(0, word)
        return [" ".join(words)] if words else []

    def split(self, text: str) -> list[str]:
        pieces: list[str] = []
        current: list[str] = []
        for unit in self._units(text):
            if current and self.count(" ".join([*current, unit])) > self.max_tokens:
                pieces.append(" ".join(current))
                current = self._overlap(current)
                if self.count(" ".join([*current, unit])) > self.max_tokens:
                    current = []
            current.append(unit)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def chunk(
        self, paragraphs: list[Paragraph], paper: PaperMetadata, file_name: str
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for (page, section), group in groupby(paragraphs, key=lambda p: (p.page_number, p.section)):
            items = list(group)
            for text in self.split(" ".join(p.text for p in items)):
                tokens = self.count(text)
                if tokens < self.min_tokens:
                    continue
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{paper.paper_id}-p{page:04d}-c{index:04d}",
                        paper_id=paper.paper_id,
                        paper_title=paper.title,
                        authors=paper.authors,
                        year=paper.year,
                        file_name=file_name,
                        page_number=page,
                        page_label=items[0].page_label,
                        section=section,
                        chunk_index=index,
                        text=text,
                        token_count=tokens,
                    )
                )
        return chunks
