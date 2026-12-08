"""Retrieval only: which section does each method pick, ignoring the 'ask HR' check?
Also prints the numbers (cosine, margin, coverage) needed to design a better 'ask HR' rule."""
import json
from pathlib import Path

from assistant.qa import _index, handbook_path, remove_tricks, split_parts
from assistant.textutil import tokens, with_bigrams
from assistant.vector import reciprocal_rank_fusion

TESTS = Path(__file__).resolve().parent / "tests"
FILES = ["my_questions.json", "held_out_questions.json", "hard_paraphrase_questions.json"]


def main() -> None:
    chunks, bm25, vocab, vectors = _index(str(handbook_path()))
    if vectors is None:
        raise SystemExit("Vector index could not be built: is the library for your backend installed?")
    print("vector backend:", "dense (MiniLM embeddings)" if vectors.model is not None else "tfidf (letters)")
    known = set(bm25.idf)
    hits = {"bm25": 0, "vector": 0, "hybrid": 0}
    covered_total = 0
    print("want | bm25 | vec | hyb | cosine | margin | coverage | question")
    for name in FILES:
        print(f"--- {name}")
        for item in json.loads((TESTS / name).read_text(encoding="utf-8")):
            part = split_parts(remove_tricks(item["question"]))[0]
            query = tokens(part, expand=True, known=known)
            if not query:
                continue
            bm25_rank = [i for i, _ in bm25.rank(with_bigrams(query))]
            vec_rank = vectors.rank(query, part)
            vec_best, cosine = vec_rank[0]
            margin = cosine - vec_rank[1][1]
            hybrid_best = reciprocal_rank_fusion([bm25_rank, [i for i, _ in vec_rank]])[0]
            weights = {t: bm25.weight(t) for t in set(query)}
            coverage = sum(w for t, w in weights.items() if t in vocab[vec_best]) / sum(weights.values())
            want = item["section"]
            picks = {"bm25": chunks[bm25_rank[0]].number, "vector": chunks[vec_best].number,
                     "hybrid": chunks[hybrid_best].number}
            if want is not None:
                covered_total += 1
                for method, number in picks.items():
                    hits[method] += number == want
            print(f"{want or '-':>5} | {picks['bm25']:>5} | {picks['vector']:>5} | {picks['hybrid']:>5} | "
                  f"{cosine:.2f} | {margin:.2f} | {coverage:.2f} | {item['question'][:55]}")
    print("\nRetrieval only (covered questions, 'ask HR' check ignored):")
    for method, count in hits.items():
        print(f"  {method}: {count}/{covered_total}")


if __name__ == "__main__":
    main()