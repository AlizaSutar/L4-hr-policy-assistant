"""Pick the sentences inside a chunk that answer the question."""
from __future__ import annotations

import re

from .bm25 import BM25
from .chunking import Chunk
from .textutil import tokens

MAX_ANSWER_CHARS = 780
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹0-9\"])")
EXCEPTION_START = re.compile(r"^(the exception|exception|except|unless|however)\b", re.I)


def _table_rows(lines: list[str]) -> list[str]:
    """Turn markdown table lines into 'Header: value; Header: value' sentences."""
    cells = [[c.strip() for c in line.strip().strip("|").split("|")] for line in lines]
    header, rows = cells[0], [r for r in cells[2:] if len(r) == len(cells[0])]
    return ["; ".join(f"{h}: {v}" for h, v in zip(header, row)) + "." for row in rows]


def split_units(chunk: Chunk) -> list[str]:
    """Break a chunk body into small answer units: sentences, list items and table rows."""
    units: list[str] = []
    table: list[str] = []
    lines = chunk.body.split("\n") + [""]
    for line in lines:
        if line.strip().startswith("|"):
            table.append(line)
            continue
        if table:
            units.extend(_table_rows(table))
            table = []
        text = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line).strip()
        if text:
            units.extend(s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip())
    return units


NUMBER_RE = re.compile(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b")


def _unit_score(query: set[str], unit: str, bm25: BM25, wants_number: bool) -> float:
    matched = query & set(tokens(unit))
    score = sum(bm25.weight(t) for t in matched)
    if wants_number and NUMBER_RE.search(unit):
        score *= 1.4          # "how long / how many" questions are answered by sentences that contain a number
    if unit.startswith("Example"):
        score *= 0.5
    if "Appendix" in unit:
        score *= 0.4          # sentences that only point to old policies are not answers
    return score


def best_sentences(chunk: Chunk, query: list[str], bm25: BM25, wants_number: bool = False,
                   already_used: set[str] | None = None) -> str:
    """The best unit, plus a close second unit, plus an exception that directly follows the best unit."""
    units = split_units(chunk)
    if not units:
        return chunk.body[:MAX_ANSWER_CHARS]
    q = set(query)
    used = already_used if already_used is not None else set()
    scores = [0.0 if u in used else _unit_score(q, u, bm25, wants_number) for u in units]
    best = max(range(len(units)), key=lambda i: (scores[i], -i))
    chosen = {best}
    if best + 1 < len(units) and EXCEPTION_START.match(units[best + 1]):
        chosen.add(best + 1)
    if wants_number and not NUMBER_RE.search(units[best]):
        with_number = [i for i in range(len(units)) if NUMBER_RE.search(units[i]) and scores[i] >= 0.3 * scores[best]]
        if with_number:
            chosen.add(max(with_number, key=lambda i: scores[i]))     # the sentence that holds the number
    others = sorted((i for i in range(len(units)) if i not in chosen), key=lambda i: scores[i], reverse=True)
    for i in others[:1]:
        if scores[i] >= 0.8 * scores[best] and scores[i] > 0:
            chosen.add(i)
    text = ""
    for i in sorted(chosen):
        piece = units[i] if not text else " " + units[i]
        if len(text) + len(piece) > MAX_ANSWER_CHARS and text:
            break
        text += piece
    used.update(units[i] for i in chosen)
    return text[:MAX_ANSWER_CHARS]
