import json
import sys

from pypdf import PdfReader

from chunker import chunk_by_sentences, chunk_text
from vector_store import index_chunks, search_index


def normalize(text):
    return " ".join(text.split()).lower()


def load_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def make_chunks(text, chunk_size, overlap, method):
    if method == "sentence":
        return chunk_by_sentences(text, chunk_size, overlap)
    return chunk_text(text, chunk_size, overlap)


def run(pdf_path, chunk_size, overlap, method="fixed", top_k=3):
    chunks = make_chunks(load_text(pdf_path), chunk_size, overlap, method)
    index_chunks(chunks, chunk_size, overlap, method)

    with open("eval_questions.json", encoding="utf-8") as f:
        questions = json.load(f)
    answerable = [q for q in questions if q["answerable"]]

    hit_1 = 0
    hit_k = 0
    misses = []
    for q in answerable:
        hits = search_index(q["question"], chunk_size, overlap, top_k, method)
        texts = [normalize(h["text"]) for h in hits]
        key = normalize(q["key_fact"])

        if key in texts[0]:
            hit_1 += 1
        if any(key in t for t in texts):
            hit_k += 1
        else:
            holders = [i for i, c in enumerate(chunks) if key in normalize(c)]
            got = [h["chunk_number"] for h in hits]
            misses.append((q["question"], got, holders))

    total = len(answerable)
    print(f"Method: {method} | size {chunk_size} | overlap {overlap} | top_k {top_k}")
    print(f"Chunks created: {len(chunks)}")
    print(f"Hit@1: {hit_1}/{total} = {hit_1 / total:.0%}")
    print(f"Hit@{top_k}: {hit_k}/{total} = {hit_k / total:.0%}")
    if misses:
        print("Missed questions:")
        for question, got, holders in misses:
            print(" -", question)
            print("   retrieved chunks:", got, "| chunk that holds the answer:", holders)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Usage: python evaluate.py <pdf_path> <chunk_size> <overlap> [fixed|sentence]")
        sys.exit(1)
    method = sys.argv[4] if len(sys.argv) == 5 else "fixed"
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), method)