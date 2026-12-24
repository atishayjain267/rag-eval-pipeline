from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pypdf import PdfReader

from chunker import chunk_text
from vector_store import index_chunks, search_index, collection_name
from llm import generate_answer

app = FastAPI(
    title="LuciText",
    description="Ask questions from documents. Answers are direct and clear and comes only from the document, and the project includes an evaluation harness.",
    version="1.0.0",
)


def read_pdf(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file")
    reader = PdfReader(file.file)
    return [page.extract_text() or "" for page in reader.pages]


@app.get("/")
def home():
    return {"message": "RAG pipeline is alive"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    pages = read_pdf(file)
    text = "\n".join(pages)
    return {
        "filename": file.filename,
        "pages": len(pages),
        "characters": len(text),
        "preview": text[:300],
    }


@app.post("/chunk")
def chunk(
    file: UploadFile = File(...),
    chunk_size: int = Query(500, ge=100, le=5000),
    overlap: int = Query(50, ge=0),
):
    if overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be smaller than chunk_size")

    text = "\n".join(read_pdf(file))
    chunks = chunk_text(text, chunk_size, overlap)

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(chunks),
        "avg_length": round(sum(len(c) for c in chunks) / len(chunks)) if chunks else 0,
        "first_chunk": chunks[0] if chunks else "",
        "second_chunk": chunks[1] if len(chunks) > 1 else "",
    }


@app.post("/index")
def index(
    file: UploadFile = File(...),
    chunk_size: int = Query(500, ge=100, le=5000),
    overlap: int = Query(50, ge=0),
):
    if overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be smaller than chunk_size")

    text = "\n".join(read_pdf(file))
    chunks = chunk_text(text, chunk_size, overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="No text found in this PDF")

    count = index_chunks(chunks, chunk_size, overlap)
    return {"collection": collection_name(chunk_size, overlap), "indexed_chunks": count}


@app.get("/search")
def search(
    question: str = Query(..., min_length=1),
    chunk_size: int = Query(500, ge=100, le=5000),
    overlap: int = Query(50, ge=0),
    top_k: int = Query(3, ge=1, le=10),
):
    try:
        results = search_index(question, chunk_size, overlap, top_k)
    except Exception:
        raise HTTPException(
            status_code=404,
            detail="No index found for these settings. Call /index first.",
        )
    return {"question": question, "results": results}

@app.get("/ask")
def ask(
    question: str = Query(..., min_length=1),
    chunk_size: int = Query(500, ge=100, le=5000),
    overlap: int = Query(50, ge=0),
    top_k: int = Query(5, ge=1, le=10),
):
    try:
        hits = search_index(question, chunk_size, overlap, top_k)
    except Exception:
        raise HTTPException(
            status_code=404,
            detail="No index found for these settings. Call /index first.",
        )

    answer = generate_answer(question, [h["text"] for h in hits])
    return {
        "question": question,
        "answer": answer,
        "sources": [
            {"chunk_number": h["chunk_number"], "distance": h["distance"]}
            for h in hits
        ],
    }