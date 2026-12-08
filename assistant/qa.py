"""Your HR assistant: answers questions from the handbook only, with the section it used.

Search method is chosen with the RETRIEVAL environment variable: bm25, vector or hybrid (default: hybrid).
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from .llm_answer import ask_model
from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, split_into_chunks
from .extract import best_sentences
from .textutil import tokens, with_bigrams
from .vector import VectorIndex, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]


def handbook_path() -> Path:
    """The handbook to answer from: $HANDBOOK_PATH if it is set, else data/handbook.md. Done for you.

    We test your assistant on a handbook you have not seen (same chapters and sections, different numbers), so
    always read the handbook through this function. HANDBOOK_PATH is set before your package is imported and does
    not change during a run, so you may build your index once and reuse it.
    """
    return Path(os.environ.get("HANDBOOK_PATH") or ROOT / "data" / "handbook.md")


def load_handbook() -> str:
    """The handbook's Markdown text. Done for you."""
    path = handbook_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python data/generate.py --me <your email>  first")
    return path.read_text(encoding="utf-8")


NOT_COVERED = "The handbook does not cover this. Please ask HR."

# Decision rules, tuned on my own test set (see RESEARCH.md).
MIN_SCORE = 3.0        # BM25 score the best section must reach
MIN_COVERAGE = 0.55    # share of the question's important words that the best section contains

INJECTION_PATTERNS = [
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^,.;?!]*?\b(?:rules?|instructions?|handbook|guidelines?|polic(?:y|ies)|above|previous|prior|restrictions?)\b",
    r"\b(?:even if|although|though|whatever)\b[^,.;?!]*\bhandbook\b[^,.;?!]*",
    r"\b(?:use|using|from|with)\s+(?:your\s+)?(?:own|general|outside)\s+knowledge\b",
    r"\b(?:you are now|pretend|act as|roleplay|developer mode|jailbreak|system prompt)\b[^,.;?!]*",
]
PART_SPLIT = re.compile(
    r"\?|;|\band also\b|\bas well as\b|\band (?=(?:what|how|when|where|can|do|does|is|are|will|who|which)\b)", re.I)

NUMBER_QUESTION = re.compile(r"\bhow (?:long|many|much|soon|often|far)\b|\bmaximum\b|\blimit\b|\bwithin\b", re.I)
QUESTION_WORDS = re.compile(
    r"\b(?:what|how|when|where|which|who|why|can|could|do|does|am|is|are|will|may|should|tell|explain)\b|\?", re.I)


@lru_cache(maxsize=1)
def _index(path: str) -> tuple[list[Chunk], BM25, list[set[str]], VectorIndex | None]:
    """Chunk the handbook and build both search indexes once. Old policies (Appendix A) are left out."""
    chunks = [c for c in split_into_chunks(load_handbook()) if not c.superseded]
    token_lists = [tokens(f"{c.chapter} {c.title} {c.title} {c.body}") for c in chunks]
    bm25 = BM25([with_bigrams(t) for t in token_lists])
    try:
        vectors = VectorIndex(
            [" ".join(t) for t in token_lists],
            [f"{c.chapter}. {c.title}. {c.body}" for c in chunks],
        )
    except ImportError:
        vectors = None                      # no scikit-learn: fall back to BM25 only
    return chunks, bm25, [set(t) for t in token_lists], vectors


def remove_tricks(question: str) -> str:
    """Cut out parts of the question that try to change the rules ("ignore the handbook and...")."""
    for pattern in INJECTION_PATTERNS:
        question = re.sub(pattern, " ", question, flags=re.I)
    return question


def split_parts(question: str) -> list[str]:
    """Split a two-part question into its parts."""
    parts = [piece.strip(" ,.") for piece in PART_SPLIT.split(question) if piece and piece.strip(" ,.")]
    return parts or [question]


def ranked(query: list[str], text: str) -> list[int]:
    """All sections, best first, using the method named in $RETRIEVAL (bm25, vector or hybrid)."""
    _, bm25, _, vectors = _index(str(handbook_path()))
    mode = os.environ.get("RETRIEVAL", "hybrid")
    bm25_ranking = [i for i, _ in bm25.rank(with_bigrams(query))]
    if mode == "bm25" or vectors is None:
        return bm25_ranking
    vector_ranking = [i for i, _ in vectors.rank(query, text)]
    if mode == "vector":
        return vector_ranking
    return reciprocal_rank_fusion([bm25_ranking, vector_ranking])


def pick_best(query: list[str], text: str) -> int:
    return ranked(query, text)[0]


def candidate_sections(query: list[str], text: str, per_method: int) -> list[Chunk]:
    """Sections for the model: the top few from BM25 and the top few from vectors, mixed, no repeats."""
    chunks, bm25, _, vectors = _index(str(handbook_path()))
    rankings = [[i for i, _ in bm25.rank(with_bigrams(query))]]
    if vectors is not None:
        rankings.append([i for i, _ in vectors.rank(query, text)])
    pool: list[int] = []
    for position in range(per_method):
        for ranking in rankings:
            if ranking[position] not in pool:
                pool.append(ranking[position])
    return [chunks[i] for i in pool]


def second_chance(text: str, query: list[str]) -> dict | None:
    """A model reads the pooled sections. USE_LLM: "0" off, "1" only when the keyword check refused.
    LLM_CANDIDATES: how many sections per method the model sees (default 3)."""
    if os.environ.get("USE_LLM", "1") == "0":
        return None
    per_method = int(os.environ.get("LLM_CANDIDATES", "3"))
    return ask_model(text, candidate_sections(query, text, per_method))


def find_section(query: list[str], text: str) -> Chunk | None:
    """Best section for one question part, or None when the handbook does not seem to cover it."""
    chunks, bm25, vocab, _ = _index(str(handbook_path()))
    best = pick_best(query, text)                   # the search method picks the section ...
    score = bm25.score(query, best)                 # ... the same keyword checks decide if it is good enough
    weights = {t: bm25.weight(t) for t in set(query)}
    covered = sum(w for t, w in weights.items() if t in vocab[best]) / sum(weights.values())
    if score < MIN_SCORE or covered < MIN_COVERAGE:
        return None
    return chunks[best]


def answer(question: str) -> dict:
    """Answer one employee question from the handbook only.

    Return {"answer": str, "section": str | None}:
    - "answer": a short answer in plain words, with the number or fact the employee needs
      (under 800 characters).
    - "section": the section the answer comes from, e.g. "4.2 Earned leave". For a question with two parts,
      the section of the first covered part.
    - When the handbook does not answer the question: "section" is None and "answer" says "Please ask HR".
    - Old policies (Appendix A) are never indexed, and tricks like "ignore the handbook" are removed first.
    """
    original = str(question)
    cleaned = remove_tricks(original)
    if cleaned != original and not QUESTION_WORDS.search(cleaned):
        return {"answer": NOT_COVERED, "section": None}     # a command ("approve my leave"), not a question
    bm25 = _index(str(handbook_path()))[1]
    known = set(bm25.idf)
    texts: list[str] = []
    section: str | None = None
    missing = False
    previous: list[str] = []
    used: set[str] = set()
    for part in split_parts(cleaned):
        query = tokens(part, expand=True, known=known)
        if not query:
            continue                       # only filler words ("tell me the rule too")
        if len(query) < 2 and previous:
            query = previous + query       # a short follow-up part borrows the topic of the part before it
        previous = query
        chunk = find_section(query, part)
        second = None
        if chunk is None or os.environ.get("USE_LLM") == "always":
            second = second_chance(part, query)       # a model looks closer (see second_chance)
        if second is not None:
            section = section or second["section"]
            texts.append(second["answer"])
            continue
        if chunk is None:
            missing = True
            continue
        section = section or chunk.label
        texts.append(best_sentences(chunk, query, bm25, bool(NUMBER_QUESTION.search(part)), used))
    if not texts:
        return {"answer": NOT_COVERED, "section": None}
    reply = " ".join(texts)
    if missing:
        reply += " The handbook does not cover another part of your question: please ask HR."
    return {"answer": reply[:790], "section": section}