import json
import math
import re
import sys
from collections import Counter

from chunker import chunk_by_sentences, chunk_text
from evaluate import load_text, normalize
from vector_store import index_chunks, search_index

KS = (1, 3, 5, 8)


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Keyword search: rewards chunks that contain the rare words of the question."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.n = len(self.docs)
        self.avg_len = sum(len(d) for d in self.docs) / self.n
        doc_freq = Counter()
        for d in self.docs:
            for word in set(d):
                doc_freq[word] += 1
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for w, c in doc_freq.items()}
        self.tf = [Counter(d) for d in self.docs]

    def rank(self, query):
        words = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            length = len(self.docs[i])
            s = 0.0
            for w in words:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            scores.append(s)
        return sorted(range(self.n), key=lambda i: -scores[i])


def fuse(rankings, k=60):
    """Reciprocal rank fusion: merge several rankings into one."""
    score = {}
    for ranking in rankings:
        for position, idx in enumerate(ranking):
            score[idx] = score.get(idx, 0) + 1 / (k + position + 1)
    return sorted(score, key=lambda i: -score[i])


def run(pdf_path, chunk_size, overlap, method, questions_file="eval_questions.json"):
    text = load_text(pdf_path)
    chunks = chunk_by_sentences(text, chunk_size, overlap) if method == "sentence" \
        else chunk_text(text, chunk_size, overlap)
    index_chunks(chunks, chunk_size, overlap, method)
    bm25 = BM25(chunks)

    with open(questions_file, encoding="utf-8") as f:
        questions = [q for q in json.load(f) if q["answerable"]]

    depth = min(len(chunks), 50)
    rows = {"vector": [], "keyword": [], "hybrid": []}
    for q in questions:
        vec = [h["chunk_number"] for h in
               search_index(q["question"], chunk_size, overlap, depth, method)]
        kw = bm25.rank(q["question"])[:depth]
        rankings = {"vector": vec, "keyword": kw, "hybrid": fuse([vec, kw])}
        key = normalize(q["key_fact"])
        for mode, ranking in rankings.items():
            rows[mode].append((q["question"], ranking))

    total = len(questions)
    print(f"Chunking: {method} | size {chunk_size} | overlap {overlap} | chunks {len(chunks)} | questions {total} | file {questions_file}\n")
    print(f"{'search mode':<12}" + "".join(f"top-{k:<11}" for k in KS))
    for mode in ("vector", "keyword", "hybrid"):
        cells = []
        for k in KS:
            hits = 0
            for (question, ranking), q in zip(rows[mode], questions):
                key = normalize(q["key_fact"])
                if any(key in normalize(chunks[i]) for i in ranking[:k]):
                    hits += 1
            cells.append(f"{hits}/{total} ({hits / total:.0%})".ljust(15))
        print(f"{mode:<12}" + "".join(cells))

    print("\nQuestions still missed by hybrid search at top-5:")
    missed = 0
    for (question, ranking), q in zip(rows["hybrid"], questions):
        key = normalize(q["key_fact"])
        if not any(key in normalize(chunks[i]) for i in ranking[:5]):
            print(" -", question)
            missed += 1
    if not missed:
        print(" (none)")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        print("Usage: python evaluate_search_modes.py <pdf_path> <chunk_size> <overlap> [fixed|sentence] [questions_file]")
        sys.exit(1)
    method = sys.argv[4] if len(sys.argv) >= 5 else "fixed"
    questions_file = sys.argv[5] if len(sys.argv) == 6 else "eval_questions.json"
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), method, questions_file)
