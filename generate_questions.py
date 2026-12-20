import json
import math
import os
import sys
import time

from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader

PAUSE_SECONDS = 6      # stay under the per-minute limit
SECTION_CHARS = 2500   # size of each text section shown to Gemini
TARGET_ANSWERABLE = 26
TARGET_UNANSWERABLE = 4


class QA(BaseModel):
    question: str
    expected_answer: str
    key_fact: str


class QAList(BaseModel):
    items: list[QA]


class AbsentQuestions(BaseModel):
    questions: list[str]


def normalize(text):
    return " ".join(text.split()).lower()


def load_text(pdf_path):
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def good_sections(text):
    sections = [text[i:i + SECTION_CHARS] for i in range(0, len(text), SECTION_CHARS)]
    keep = []
    for s in sections:
        letters = sum(c.isalpha() for c in s)
        if len(s) >= 1200 and letters / max(len(s), 1) > 0.6:  # skip tables and junk
            keep.append(s)
    return keep


def pick_evenly(items, count):
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def ask_json(client, model, prompt, schema):
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=schema
    )
    for attempt in range(1, 4):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            return schema.model_validate_json(response.text)
        except Exception as error:
            if "PerDay" in str(error):
                raise
            if attempt == 3:
                raise
            print(f"   (retry {attempt}: {str(error)[:80]})")
            time.sleep(30)


def run(pdf_path):
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set the GEMINI_MODEL environment variable first")
    client = genai.Client()

    text = load_text(pdf_path)
    full = normalize(text)
    sections = pick_evenly(good_sections(text), math.ceil(TARGET_ANSWERABLE / 2) + 6)
    print(f"Document: {len(text)} characters, using {len(sections)} sections")

    answerable = []
    seen = set()
    dropped = 0
    try:
        for n, section in enumerate(sections, start=1):
            if len(answerable) >= TARGET_ANSWERABLE:
                break
            prompt = (
                "Read the passage below and write 2 factual questions that can be answered "
                "ONLY from this passage.\n"
                "Rules:\n"
                "- Each question must make sense on its own: include the specific subject, "
                "year or place. Never say 'in the passage' or 'according to the text'.\n"
                "- expected_answer: short, under 15 words.\n"
                "- key_fact: a short phrase (3 to 8 words) copied EXACTLY, character for "
                "character, from the passage, which contains or proves the answer. Prefer "
                "numbers, names and dates. No line breaks.\n"
                "- Avoid questions about tables of numbers.\n\n"
                f"PASSAGE:\n{section}"
            )
            result = ask_json(client, model, prompt, QAList)
            for qa in result.items:
                key = normalize(qa.key_fact)
                if not key or key not in full or normalize(qa.question) in seen:
                    dropped += 1
                    continue
                seen.add(normalize(qa.question))
                answerable.append(qa)
            print(f"[section {n}/{len(sections)}] kept so far: {len(answerable)}")
            time.sleep(PAUSE_SECONDS)

        intro = text[:3000]
        prompt = (
            f"Here is the start of a document:\n\n{intro}\n\n"
            f"Write {TARGET_UNANSWERABLE + 3} questions on the same topic that a curious reader "
            "might ask, but that this document almost certainly does NOT answer (for example "
            "about other years, other countries, future plans, or details not covered). "
            "Each question must make sense on its own."
        )
        absent = ask_json(client, model, prompt, AbsentQuestions).questions
    except Exception as error:
        print("\nStopped early:", str(error)[:200])
        absent = []

    answerable = answerable[:TARGET_ANSWERABLE]
    items = []
    for qa in answerable:
        items.append({
            "id": len(items) + 1, "question": qa.question,
            "expected_answer": qa.expected_answer, "key_fact": qa.key_fact, "answerable": True,
        })
    for q in absent[:TARGET_UNANSWERABLE]:
        items.append({
            "id": len(items) + 1, "question": q,
            "expected_answer": "I don't know based on the document.", "key_fact": "",
            "answerable": False,
        })

    out = "eval_questions_generated.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(items)} questions to {out} "
          f"({len(answerable)} answerable, {len(items) - len(answerable)} unanswerable)")
    print(f"Dropped {dropped} questions whose key_fact was not found word for word in the PDF.\n")
    for it in items:
        tag = "ANSWERABLE  " if it["answerable"] else "UNANSWERABLE"
        print(f"{it['id']:>2} [{tag}] {it['question']}")
        print(f"      expected: {it['expected_answer']}")
    print("\nNEXT: review every line. Delete wrong or unclear questions, fix expected answers,")
    print("and check each UNANSWERABLE question with Ctrl+F in the PDF.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python generate_questions.py <pdf_path>")
        sys.exit(1)
    run(sys.argv[1])
