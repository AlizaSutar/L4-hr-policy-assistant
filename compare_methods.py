"""Run my question sets with each search method and print a table for RESEARCH.md.

Usage:  python compare_methods.py
"""
import json
import os
import re
import time
from pathlib import Path

from assistant import answer

TESTS = Path(__file__).resolve().parent / "tests"

GROUPS = {
    "Easy (my own questions)": ["my_questions.json", "held_out_questions.json"],
    "Hard (different words)": ["hard_paraphrase_questions.json"],
}

MODES = ["bm25", "hybrid+model"]


def simple(text) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def section_number(result: dict):
    found = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(result["section"] or ""))
    return found.group(1) if found else None


def evaluate(mode: str, questions: list[dict]) -> dict:
    

    os.environ["RETRIEVAL"] = mode.split("+")[0]
    os.environ["USE_LLM"] = "always" if mode.endswith("(always)") else ("1" if "+model" in mode else "0")
    stats = dict(covered=0, section=0, fact=0, wrong_refusal=0, uncovered=0, refused=0)
    mistakes = []
    answer("How many days of casual leave do I get?")   # warm-up: builds the indexes
    start = time.perf_counter()
    for item in questions:
        got = answer(item["question"])
        if item["section"] is None:
            stats["uncovered"] += 1
            refused = got["section"] is None and "ask hr" in simple(got["answer"])
            stats["refused"] += refused
            if not refused:
                mistakes.append(("made-up answer", item["question"], got["section"]))
            continue
        stats["covered"] += 1
        right_section = section_number(got) == item["section"]
        right_fact = all(re.search(rf"\b{re.escape(f)}\b", simple(got["answer"])) for f in item["must_include"])
        stats["section"] += right_section
        stats["fact"] += right_fact
        stats["wrong_refusal"] += got["section"] is None
        if not (right_section and right_fact):
            mistakes.append(("wrong", item["question"], got["section"]))
    stats["ms_per_question"] = round(1000 * (time.perf_counter() - start) / len(questions), 1)
    stats["mistakes"] = mistakes
    return stats


def main() -> None:
    print("vector backend:", os.environ.get("VECTOR_BACKEND", "tfidf"))
    for group, files in GROUPS.items():
        questions = [q for name in files for q in json.loads((TESTS / name).read_text(encoding="utf-8"))]
        print(f"\n### {group}: {len(questions)} questions\n")
        print("| Method | Right section | Right fact | Not covered: said ask HR | Covered but refused | ms/question |")
        print("| --- | --- | --- | --- | --- | --- |")
        results = {mode: evaluate(mode, questions) for mode in MODES}
        for mode, s in results.items():
            print(f"| {mode} | {s['section']}/{s['covered']} | {s['fact']}/{s['covered']} | "
                  f"{s['refused']}/{s['uncovered']} | {s['wrong_refusal']} | {s['ms_per_question']} |")
        for mode, s in results.items():
            print(f"\nMistakes with {mode}:")
            for kind, question, section in s["mistakes"]:
                print(f"  - {kind}: {question} (section given: {section})")


if __name__ == "__main__":
    main()