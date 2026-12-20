import os

from google import genai


def generate_answer(question, chunks):
    model = os.getenv("GEMINI_MODEL")
    if not model:
        raise RuntimeError("Set the GEMINI_MODEL environment variable first")

    context = "\n\n---\n\n".join(chunks)
    prompt = f"""You answer questions using ONLY the context below. Do not use outside knowledge.

The question may be worded differently from the context: it can use synonyms or
describe things in other words. Judge by meaning, not by exact words. If the context
contains the information needed to answer, give the answer.

Only if the information needed is truly not in the context, reply exactly:
I don't know based on the document.

Context:
{context}

Question: {question}

Answer in 1-3 sentences."""

    client = genai.Client()  # reads GOOGLE_API_KEY from the environment
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text