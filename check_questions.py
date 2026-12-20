import json
import sys

from pypdf import PdfReader


def normalize(text):
    return " ".join(text.split()).lower()


if len(sys.argv) not in (2, 3):
    print("Usage: python check_questions.py <pdf_path> [questions_file]")
    sys.exit(1)

pdf_path = sys.argv[1]
questions_file = sys.argv[2] if len(sys.argv) == 3 else "eval_questions.json"

reader = PdfReader(pdf_path)
text = normalize("\n".join(page.extract_text() or "" for page in reader.pages))

with open(questions_file, encoding="utf-8") as f:
    questions = json.load(f)

answerable = [q for q in questions if q["answerable"]]
missing = [q for q in answerable if normalize(q["key_fact"]) not in text]

print(f"Questions: {len(questions)} ({len(answerable)} answerable, "
      f"{len(questions) - len(answerable)} unanswerable)")
if missing:
    print(f"\n{len(missing)} key fact(s) NOT found in {pdf_path}:")
    for q in missing:
        print(f" - id {q['id']}: {q['key_fact']}")
else:
    print(f"All {len(answerable)} key facts were found in {pdf_path}. You are ready to run the tests.")
