import json
import os
import sys
import time

from google import genai
from google.genai import types
from pydantic import BaseModel


class Item(BaseModel):
    id: int
    question: str


class Items(BaseModel):
    items: list[Item]


def run(src="eval_questions.json", dst="eval_questions_paraphrased.json"):
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise SystemExit("Set the GEMINI_MODEL environment variable first")

    with open(src, encoding="utf-8") as f:
        questions = json.load(f)

    listing = "\n".join(f"{q['id']}. {q['question']}" for q in questions)
    prompt = (
        "Rewrite each question below the way a real person who has NOT read the document "
        "would ask it.\n"
        "Rules:\n"
        "- Keep the exact meaning, and keep proper nouns, numbers and acronyms unchanged.\n"
        "- Change all other wording: use synonyms and a different sentence structure, so the "
        "new question shares as few ordinary words with the original as possible.\n"
        "- Do not add new facts and do not give away the answer.\n"
        "- Return every id exactly once.\n\n"
        f"QUESTIONS:\n{listing}"
    )
    client = genai.Client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json", response_schema=Items
    )
    response = None
    for attempt in range(1, 7):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            break
        except Exception as error:
            text = str(error)
            if "PerDay" in text:
                raise SystemExit("The daily quota for this model is used up. Try again later.")
            if attempt == 6:
                raise
            wait = 20 * attempt
            print(f"Google is busy ({text[:60]}). Waiting {wait} seconds, then trying again ({attempt}/5)...")
            time.sleep(wait)
    new = {i.id: i.question for i in Items.model_validate_json(response.text).items}

    out = []
    for q in questions:
        item = dict(q)
        item["original_question"] = q["question"]
        item["question"] = new.get(q["id"], q["question"])
        out.append(item)

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"Wrote {dst}\n")
    for item in out:
        same = " (UNCHANGED)" if item["question"] == item["original_question"] else ""
        print(f"{item['id']:>2} OLD: {item['original_question']}")
        print(f"   NEW: {item['question']}{same}")
    print("\nRead the pairs. If a new question changed the meaning, tell me its number.")


if __name__ == "__main__":
    run(*sys.argv[1:3])
