import json
import os
import sys
import time

from google import genai
from google.genai import types
from pydantic import BaseModel

from chunker import chunk_by_sentences, chunk_text
from evaluate import load_text, normalize
from evaluate_search_modes import fuse
from vector_store import index_chunks, search_index

KS = (1, 3, 5, 8)


class Item(BaseModel):
    id: int
    query: str


class Items(BaseModel):
    items: list[Item]


def rewrite_all(client, model, questions, cache_file):
    if os.path.exists(cache_file):
        with open(cache_file, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}

    listing = "\n".join(f"{q['id']}. {q['question']}" for q in questions)
    prompt = (
        "You help a document search engine. For each user question below, write ONE search "
        "query that will match the text of a document better.\n"
        "Rules:\n"
        "- Expand abbreviations and acronyms into their full forms, and keep the abbreviation too.\n"
        "- Add 2 to 4 closely related keywords or synonyms.\n"
        "- Keep names, numbers and years unchanged.\n"
        "- Do NOT answer the question. Maximum 40 words per query.\n"
        "- Return every id exactly once.\n\n"
        f"QUESTIONS:\n{listing}"
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Items
    )
    for attempt in range(1, 7):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            break
        except Exception as error:
            text = str(error)
            if "PerDay" in text or attempt == 6:
                raise
            wait = 20 * attempt
            print(f"   (Google is busy: {text[:60]}... waiting {wait}s)")
            time.sleep(wait)
    rewrites = {i.id: i.query for i in Items.model_validate_json(response.text).items}
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(rewrites, f, indent=2, ensure_ascii=False)
    return rewrites


def run(pdf_path, chunk_size, overlap, method):
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set the GEMINI_MODEL environment variable first")
    client = genai.Client()

    text = load_text(pdf_path)
    chunks = chunk_by_sentences(text, chunk_size, overlap) if method == "sentence" \
        else chunk_text(text, chunk_size, overlap)
    index_chunks(chunks, chunk_size, overlap, method)
    depth = min(len(chunks), 50)

    for label, file in (("ORIGINAL questions", "eval_questions.json"),
                        ("PARAPHRASED questions", "eval_questions_paraphrased.json")):
        if not os.path.exists(file):
            continue
        with open(file, encoding="utf-8") as f:
            questions = [q for q in json.load(f) if q["answerable"]]
        rewrites = rewrite_all(client, model, questions, f"rewrites_{os.path.splitext(file)[0]}.json")

        rankings = {"original query": [], "rewritten query": [], "both combined": []}
        shown = 0
        for q in questions:
            rewritten = rewrites.get(q["id"], q["question"])
            a = [h["chunk_number"] for h in search_index(q["question"], chunk_size, overlap, depth, method)]
            b = [h["chunk_number"] for h in search_index(rewritten, chunk_size, overlap, depth, method)]
            rankings["original query"].append(a)
            rankings["rewritten query"].append(b)
            rankings["both combined"].append(fuse([a, b]))
            if shown < 4:
                print(f"   e.g. {q['question']}\n        -> {rewritten}")
                shown += 1

        total = len(questions)
        print(f"\n{label} ({file}, {total} questions, chunks {len(chunks)}, {method} {chunk_size}/{overlap})")
        print(f"{'query used':<17}" + "".join(f"top-{k:<11}" for k in KS))
        for mode, lists in rankings.items():
            cells = []
            for k in KS:
                hits = sum(
                    any(normalize(q["key_fact"]) in normalize(chunks[c]) for c in ranking[:k])
                    for q, ranking in zip(questions, lists)
                )
                cells.append(f"{hits}/{total} ({hits / total:.0%})".ljust(15))
            print(f"{mode:<17}" + "".join(cells))
        print()


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Usage: python evaluate_rewrite.py <pdf_path> <chunk_size> <overlap> [fixed|sentence]")
        sys.exit(1)
    method = sys.argv[4] if len(sys.argv) == 5 else "fixed"
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), method)
