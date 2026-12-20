import hashlib
import json
import os
import sys
import time

import numpy as np
from google import genai
from google.genai import types

from chunker import chunk_by_sentences, chunk_text
from evaluate import load_text, normalize
from evaluate_search_modes import BM25, fuse

KS = (1, 3, 5, 8)
DIM = 768            # smaller vectors: faster and plenty accurate for this size of project
BATCH = 40           # texts per embedding call
PAUSE_SECONDS = 15   # keeps us under the per-minute token limit


def embed(client, model, texts, task_type):
    vectors = []
    for start in range(0, len(texts), BATCH):
        batch = texts[start:start + BATCH]
        for attempt in range(1, 7):
            try:
                response = client.models.embed_content(
                    model=model, contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
                )
                vectors.extend(e.values for e in response.embeddings)
                break
            except Exception as error:
                text = str(error)
                if "PerDay" in text:
                    raise SystemExit("The daily quota for this model is used up. Try again later.")
                if attempt == 6:
                    raise
                wait = 20 * attempt
                print(f"   (Google is busy: {text[:60]}... waiting {wait}s)")
                time.sleep(wait)
        print(f"   embedded {min(start + BATCH, len(texts))}/{len(texts)}")
        if start + BATCH < len(texts):
            time.sleep(PAUSE_SECONDS)
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def chunk_embeddings(client, model, chunks):
    key = hashlib.md5((model + str(DIM) + "||".join(chunks)).encode("utf-8")).hexdigest()[:12]
    cache = f"emb_cache_{key}.npy"
    if os.path.exists(cache):
        print(f"Loaded saved chunk embeddings from {cache}")
        return np.load(cache)
    print(f"Embedding {len(chunks)} chunks with {model} (this takes a few minutes)...")
    matrix = embed(client, model, chunks, "RETRIEVAL_DOCUMENT")
    np.save(cache, matrix)
    return matrix


def table(title, chunks, chunk_matrix, client, model, bm25, questions_file):
    with open(questions_file, encoding="utf-8") as f:
        questions = [q for q in json.load(f) if q["answerable"]]
    query_matrix = embed(client, model, [q["question"] for q in questions], "RETRIEVAL_QUERY")

    rankings = {"gemini vector": [], "gemini hybrid": []}
    for i, q in enumerate(questions):
        scores = chunk_matrix @ query_matrix[i]
        vec = list(np.argsort(-scores)[:50])
        kw = bm25.rank(q["question"])[:50]
        rankings["gemini vector"].append(vec)
        rankings["gemini hybrid"].append(fuse([vec, kw]))

    total = len(questions)
    print(f"\n{title} ({questions_file}, {total} questions)")
    print(f"{'search mode':<15}" + "".join(f"top-{k:<11}" for k in KS))
    for mode, lists in rankings.items():
        cells = []
        for k in KS:
            hits = sum(
                any(normalize(q["key_fact"]) in normalize(chunks[int(c)]) for c in ranking[:k])
                for q, ranking in zip(questions, lists)
            )
            cells.append(f"{hits}/{total} ({hits / total:.0%})".ljust(15))
        print(f"{mode:<15}" + "".join(cells))


def run(pdf_path, chunk_size, overlap, method, model):
    text = load_text(pdf_path)
    chunks = chunk_by_sentences(text, chunk_size, overlap) if method == "sentence" \
        else chunk_text(text, chunk_size, overlap)
    client = genai.Client()
    chunk_matrix = chunk_embeddings(client, model, chunks)
    bm25 = BM25(chunks)
    print(f"\nChunking: {method} | size {chunk_size} | overlap {overlap} | chunks {len(chunks)} | model {model}")
    for label, file in (("ORIGINAL questions", "eval_questions.json"),
                        ("PARAPHRASED questions", "eval_questions_paraphrased.json")):
        if os.path.exists(file):
            table(label, chunks, chunk_matrix, client, model, bm25, file)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6):
        print("Usage: python evaluate_embeddings.py <pdf_path> <chunk_size> <overlap> [fixed|sentence] [model]")
        sys.exit(1)
    method = sys.argv[4] if len(sys.argv) >= 5 else "fixed"
    model = sys.argv[5] if len(sys.argv) == 6 else "gemini-embedding-001"
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), method, model)
