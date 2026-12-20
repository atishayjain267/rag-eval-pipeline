import json
import os
import sys
import time

from google import genai
from google.genai import types
from pydantic import BaseModel

from evaluate import load_text, make_chunks
from llm import generate_answer
from vector_store import index_chunks, search_index

PAUSE_SECONDS = 8   # short pause between Gemini calls
JUDGE_BATCH = 6     # answers graded per judge call (fewer calls = less quota)


class QuotaReached(Exception):
    pass


class ItemVerdict(BaseModel):
    id: int
    correct: bool
    faithful: bool
    reason: str


class BatchVerdict(BaseModel):
    verdicts: list[ItemVerdict]


def call_with_retry(fn, tries=3, wait=30):
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as error:
            text = str(error)
            if "PerDay" in text:  # the daily free quota is used up: retrying is useless
                raise QuotaReached(text[:200])
            if attempt == tries:
                raise
            print(f"   (retry {attempt} after error: {text[:80]})")
            time.sleep(wait)


def judge_batch(client, model, items):
    blocks = []
    for it in items:
        blocks.append(
            f"### Item {it['id']}\n"
            f"Question: {it['question']}\n"
            f"Expected answer: {it['expected']}\n"
            f"Retrieved context:\n{it['context']}\n"
            f"System answer: {it['answer']}\n"
        )
    prompt = (
        "You are a strict grader of a document question-answering system.\n"
        "Grade every item below.\n\n"
        "For each item decide:\n"
        "- correct: true if the system answer states the same fact as the expected "
        "answer (wording may differ). If the expected answer is \"I don't know based "
        "on the document.\", then correct is true only if the system answer says it "
        "does not know or cannot answer from the document.\n"
        "- faithful: true if every factual claim in the system answer is supported by "
        "that item's retrieved context. An answer that says it does not know counts "
        "as faithful.\n"
        "Give a one-sentence reason. Return one verdict per item, using the item's id.\n\n"
        + "\n".join(blocks)
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=BatchVerdict
    )
    response = client.models.generate_content(model=model, contents=prompt, config=config)
    return BatchVerdict.model_validate_json(response.text).verdicts


def save(path, progress):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def run(pdf_path, chunk_size, overlap, method, top_k=3, questions_file="eval_questions.json"):
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set the GEMINI_MODEL environment variable first")
    client = genai.Client()

    chunks = make_chunks(load_text(pdf_path), chunk_size, overlap, method)
    index_chunks(chunks, chunk_size, overlap, method)

    with open(questions_file, encoding="utf-8") as f:
        questions = json.load(f)

    tag = os.path.splitext(os.path.basename(questions_file))[0].replace("eval_questions", "").strip("_") or "original"
    run_name = f"{method}_{chunk_size}_{overlap}_k{top_k}_{tag}"
    progress_file = f"progress_{run_name}.json"
    if os.path.exists(progress_file):
        with open(progress_file, encoding="utf-8") as f:
            progress = json.load(f)
        print(f"Resuming from {progress_file}: "
              f"{len(progress['answers'])} answers, {len(progress['verdicts'])} verdicts saved")
    else:
        progress = {"answers": {}, "verdicts": {}}

    try:
        # Stage 1: answer every question (one Gemini call each)
        for i, q in enumerate(questions, start=1):
            key = str(q["id"])
            if key in progress["answers"]:
                continue
            hits = search_index(q["question"], chunk_size, overlap, top_k, method)
            texts = [h["text"] for h in hits]
            answer = call_with_retry(lambda: generate_answer(q["question"], texts))
            progress["answers"][key] = {"answer": answer, "context": "\n\n---\n\n".join(texts)}
            save(progress_file, progress)
            print(f"[answer {i}/{len(questions)}] {q['question']}")
            time.sleep(PAUSE_SECONDS)

        # Stage 2: grade the answers in small batches
        pending = [q for q in questions if str(q["id"]) not in progress["verdicts"]]
        for start in range(0, len(pending), JUDGE_BATCH):
            batch = pending[start:start + JUDGE_BATCH]
            items = [{
                "id": q["id"],
                "question": q["question"],
                "expected": q["expected_answer"],
                "context": progress["answers"][str(q["id"])]["context"],
                "answer": progress["answers"][str(q["id"])]["answer"],
            } for q in batch]
            verdicts = call_with_retry(lambda: judge_batch(client, model, items))
            wanted = {q["id"] for q in batch}
            for v in verdicts:
                if v.id in wanted:
                    progress["verdicts"][str(v.id)] = v.model_dump()
            save(progress_file, progress)
            print(f"[graded {min(start + JUDGE_BATCH, len(pending))}/{len(pending)}]")
            time.sleep(PAUSE_SECONDS)
    except QuotaReached as error:
        print("\nThe daily Gemini quota for this model is used up.")
        print(f"Progress is saved in {progress_file}.")
        print("Run the SAME command again after the quota resets (or with another "
              "GEMINI_MODEL); it continues where it stopped.")
        print("Details:", error)
        sys.exit(0)

    missing = [q["id"] for q in questions if str(q["id"]) not in progress["verdicts"]]
    if missing:
        print(f"\nStill missing verdicts for question ids {missing}. Run the same command again.")
        sys.exit(0)

    results = []
    for q in questions:
        a = progress["answers"][str(q["id"])]
        v = progress["verdicts"][str(q["id"])]
        results.append({
            "id": q["id"], "question": q["question"], "answerable": q["answerable"],
            "expected": q["expected_answer"], "answer": a["answer"],
            "correct": v["correct"], "faithful": v["faithful"], "reason": v["reason"],
        })

    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    correct = sum(r["correct"] for r in answerable)
    faithful = sum(r["faithful"] for r in results)
    refused = sum(r["correct"] for r in unanswerable)

    print()
    print(f"Method: {method} | size {chunk_size} | overlap {overlap} | top_k {top_k} | questions {tag} | model {model}")
    print(f"Correct answers:        {correct}/{len(answerable)} = {correct / len(answerable):.0%}")
    print(f"Faithful answers:       {faithful}/{len(results)} = {faithful / len(results):.0%}")
    print(f"Correct 'I don't know': {refused}/{len(unanswerable)} = {refused / len(unanswerable):.0%}")

    failures = [r for r in results if not (r["correct"] and r["faithful"])]
    if failures:
        print("\nProblem answers:")
        for r in failures:
            print(f" - {r['question']}")
            print(f"   answer: {r['answer']}")
            print(f"   judge: correct={r['correct']} faithful={r['faithful']} | {r['reason']}")

    out_file = f"answers_{run_name}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved details to {out_file}")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5, 6, 7):
        print("Usage: python evaluate_answers.py <pdf_path> <chunk_size> <overlap> [fixed|sentence] [top_k] [questions_file]")
        sys.exit(1)
    method = sys.argv[4] if len(sys.argv) >= 5 else "fixed"
    top_k = int(sys.argv[5]) if len(sys.argv) >= 6 else 3
    questions_file = sys.argv[6] if len(sys.argv) == 7 else "eval_questions.json"
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), method, top_k, questions_file)
