"""A small fictional corpus whose papers deliberately disagree.

Real papers rarely contradict each other on demand, so conflict detection is tested here.
The papers are marked "Synthetic" in their titles and are never mixed into the real index.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

PAGE_WIDTH, PAGE_HEIGHT = 612, 792
LEFT, RIGHT, TOP, BOTTOM = 72, 540, 72, 700


@dataclass(frozen=True)
class SyntheticPaper:
    file_name: str
    title: str
    abstract: str
    sections: list[tuple[str, list[str]]]  # heading, paragraphs


PAPERS = [
    SyntheticPaper(
        "synthetic_paper_a.pdf",
        "Dropout and Warmup in Small Language Models (Synthetic Paper A)",
        "We study regularization and optimization choices for small language models with 20M "
        "parameters. On the WikiText-2 benchmark, a dropout rate of 0.1 reduced validation "
        "perplexity by 4.2 percent compared with no dropout. We also find that a linear learning "
        "rate warmup of 500 steps was required for stable training.",
        [
            ("1 Introduction", [
                "Small language models are widely used on edge devices, yet their training recipes "
                "are less studied than those of large models. This synthetic paper examines two "
                "common choices, dropout and learning rate warmup, in a controlled setup."]),
            ("2 Experimental Setup", [
                "All models have 20M parameters and 6 layers. They were trained for 40,000 steps "
                "with the AdamW optimizer and a batch size of 64 on WikiText-2."]),
            ("3 Results", []),
            ("3.1 Dropout", [
                "With no dropout the validation perplexity was 98.4. With a dropout rate of 0.1 it "
                "was 94.3, which is a relative reduction of 4.2 percent."]),
            ("3.2 Warmup", [
                "Without warmup, 3 of 5 runs diverged. With a linear learning rate warmup of 500 "
                "steps, all 5 runs converged."]),
            ("4 Conclusion", [
                "Dropout of 0.1 helps small language models on WikiText-2, and warmup stabilises "
                "training."]),
        ],
    ),
    SyntheticPaper(
        "synthetic_paper_b.pdf",
        "Dropout Hurts Small Language Models (Synthetic Paper B)",
        "We revisit dropout for small language models with 25M parameters. On the WikiText-2 "
        "benchmark, a dropout rate of 0.1 increased validation perplexity by 3.1 percent compared "
        "with no dropout. We argue that small models underfit, so removing capacity with dropout "
        "is harmful.",
        [
            ("1 Introduction", [
                "Dropout is a default regularizer in many training recipes. This synthetic paper "
                "tests whether it remains useful when the model is small and the dataset is "
                "modest."]),
            ("2 Experimental Setup", [
                "All models have 25M parameters and 8 layers. They were trained for 50,000 steps "
                "with the Adam optimizer and a batch size of 32 on WikiText-2."]),
            ("3 Results", [
                "With no dropout the validation perplexity was 91.0. With a dropout rate of 0.1 it "
                "was 93.8, which is a relative increase of 3.1 percent."]),
            ("4 Conclusion", ["We recommend training small language models without dropout."]),
        ],
    ),
    SyntheticPaper(
        "synthetic_paper_c.pdf",
        "Do Small Language Models Need Learning Rate Warmup? (Synthetic Paper C)",
        "We find that learning rate warmup is unnecessary for small language models up to 30M "
        "parameters. Across 10 runs with seeds 1 to 10, models trained without warmup converged "
        "in every run. In a separate vision experiment on CIFAR-10 with ResNet-18, dropout of 0.1 "
        "reduced test accuracy from 93.1 percent to 92.4 percent.",
        [
            ("1 Introduction", [
                "Warmup is often treated as mandatory. This synthetic paper tests that assumption "
                "on small language models and, briefly, on a small vision model."]),
            ("2 Experimental Setup", [
                "Language models have 10M to 30M parameters and were trained on WikiText-2 with "
                "the AdamW optimizer. The vision model is ResNet-18 trained on CIFAR-10."]),
            ("3 Results", [
                "Without warmup, all 10 runs converged to within 1 percent of the final perplexity "
                "of runs with warmup. Dropout of 0.1 on CIFAR-10 reduced test accuracy from 93.1 "
                "percent to 92.4 percent."]),
            ("4 Conclusion", ["Warmup can be skipped for small language models in our setting."]),
        ],
    ),
]


def _line_count(text: str, font: str, size: float) -> int:
    """Greedy word wrap, to size a text box exactly."""
    lines, current = 1, ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and pymupdf.get_text_length(candidate, fontname=font, fontsize=size) > RIGHT - LEFT:
            lines, current = lines + 1, word
        else:
            current = candidate
    return lines


class _Writer:
    def __init__(self, doc: pymupdf.Document) -> None:
        self.doc = doc
        self.page = doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
        self.y = float(TOP)

    def _room(self, height: float) -> None:
        if self.y + height > BOTTOM:
            self._footer()
            self.page = self.doc.new_page(width=PAGE_WIDTH, height=PAGE_HEIGHT)
            self.y = float(TOP)

    def _footer(self) -> None:
        self.page.insert_text((300, 745), str(self.page.number + 1), fontsize=9)

    def heading(self, text: str, size: float) -> None:
        self._room(size * 2.5)
        self.page.insert_text((LEFT, self.y + size), text, fontsize=size, fontname="hebo")
        self.y += size * 1.9

    def paragraph(self, text: str, size: float = 10) -> None:
        height = _line_count(text, "helv", size) * size * 1.35 + 8
        self._room(height)
        rect = pymupdf.Rect(LEFT, self.y, RIGHT, self.y + height)
        if self.page.insert_textbox(rect, text, fontsize=size, fontname="helv") < 0:
            raise ValueError("text did not fit its box")
        self.y += height + 6

    def title(self, text: str) -> None:
        height = _line_count(text, "hebo", 16) * 16 * 1.4 + 12
        rect = pymupdf.Rect(LEFT, self.y, RIGHT, self.y + height)
        if self.page.insert_textbox(rect, text, fontsize=16, fontname="hebo") < 0:
            raise ValueError("title did not fit its box")
        self.y += height + 14


def write_paper(paper: SyntheticPaper, directory: Path) -> Path:
    doc = pymupdf.open()
    writer = _Writer(doc)
    writer.title(paper.title)
    writer.heading("Abstract", 12)
    writer.paragraph(paper.abstract)
    for heading, paragraphs in paper.sections:
        writer.heading(heading, 10.5 if heading[1:2] == "." else 12)
        for text in paragraphs:
            writer.paragraph(text)
    writer._footer()
    path = directory / paper.file_name
    doc.save(path)
    doc.close()
    return path


def write_corpus(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return [write_paper(paper, directory) for paper in PAPERS]
