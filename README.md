# DocuLid

# Lucid and Valid answers from your documents

A FastAPI service that answers questions about PDF documents using retrieval-augmented generation (RAG) with Google Gemini, plus an **evaluation harness** that measures how good the retrieval and the answers actually are.

![Answer from the report](docs/demo.png)

![A question the document cannot answer](docs/demo-idk.png)

Most RAG demos stop at "it answers questions". This project goes further: it runs repeatable experiments on chunking, search method, number of retrieved chunks and prompt wording, and reports what helped and what did not.

## How it works

```
PDF -> text (pypdf) -> chunks (fixed-size or sentence-aware) -> embeddings + vector index (ChromaDB)
question -> top-k similar chunks -> Gemini answers using ONLY those chunks (or says "I don't know")
```

- **Grounded answers:** the prompt forces the model to answer from the retrieved text and to reply "I don't know based on the document." when the information is missing.
- **Swappable parts:** chunking method, chunk size, overlap and number of chunks are parameters, so each can be tested.

## API endpoints

| Endpoint       | What it does                                                                       |
| -------------- | ---------------------------------------------------------------------------------- |
| `POST /upload` | Reads a PDF and returns page count and a text preview                              |
| `POST /chunk`  | Shows how a PDF is split for a given chunk size and overlap                        |
| `POST /index`  | Chunks a PDF and stores it in ChromaDB                                             |
| `GET /search`  | Returns the closest chunks for a question, with distances                          |
| `GET /ask`     | Retrieves chunks and returns a grounded answer plus its sources (default 5 chunks) |

Interactive docs are available at `/docs` when the server is running.

## Setup

Requires Python 3 (developed and tested on 3.14) and a free Gemini API key from Google AI Studio.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

$env:GOOGLE_API_KEY="your-key"       # macOS/Linux: export GOOGLE_API_KEY="your-key"
$env:GEMINI_MODEL="gemini-3.5-flash-lite"   # any Gemini text model your key can use

python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs, call `POST /index` with a PDF, then `GET /ask`.
Never commit your API key. The key is read from environment variables only.

## Evaluation harness

Every score below comes from scripts in this repo.

| Script                     | Purpose                                                                                                                 |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `generate_questions.py`    | Asks Gemini for questions plus an exact supporting phrase from the PDF, and discards any phrase not found word for word |
| `paraphrase_questions.py`  | Rewrites questions with different wording to test search without word overlap                                           |
| `check_questions.py`       | Verifies every supporting phrase exists in your copy of the PDF                                                         |
| `evaluate.py`              | Retrieval score: is the supporting phrase inside the top-k retrieved chunks?                                            |
| `evaluate_search_modes.py` | Compares meaning search, keyword search (BM25) and hybrid                                                               |
| `evaluate_embeddings.py`   | Compares the local embedding model with Gemini embeddings                                                               |
| `evaluate_rewrite.py`      | Tests query rewriting before search                                                                                     |
| `evaluate_answers.py`      | Answer score: Gemini answers each question, a second Gemini call grades it for correctness and faithfulness             |

```powershell
python evaluate.py report.pdf 500 50 fixed
python evaluate_answers.py report.pdf 500 50 fixed 5 eval_questions.json
```

## Test data

- **Sample handbook** (`sample_student_handbook.pdf`): a 3-page fictional document used to build and debug the pipeline.
- **Real report:** _National Strategy for Artificial Intelligence_ (NITI Aayog, 114 pages, English, text-based). It is not included in this repo; download it from NITI Aayog's website and save it as `report.pdf`.
- **Questions:** 26 answerable + 4 unanswerable ("not in the document"). Generated with Gemini from the report text, then checked by hand against the report. A second, reworded version tests search without word overlap.

## Results

All results use `gemini-3.5-flash-lite` for answering and grading. "Hit@k" means the supporting phrase was found in the top-k retrieved chunks.

### 1. Chunking (real report, local embedding model, top-3, first prompt)

| Chunking                    | Chunks | Hit@1 | Hit@3 | Correct answers | Faithful | "I don't know" |
| --------------------------- | ------ | ----- | ----- | --------------- | -------- | -------------- |
| Fixed 500 chars, overlap 50 | 624    | 69%   | 81%   | 24/26 (92%)     | 29/30    | 4/4            |
| Sentence-aware, 500 chars   | 996    | 69%   | 81%   | 25/26 (96%)     | 30/30    | 4/4            |

On the small handbook, sentence-aware chunking looked better (Hit@1 88% vs 77%). On the real report the two tied on retrieval, so neither method is claimed to be better.

### 2. Search method (fixed 500/50, retrieval Hit@1 / 3 / 5 / 8)

| Search                 | Original questions | Reworded questions |
| ---------------------- | ------------------ | ------------------ |
| Meaning-based (vector) | 69 / 81 / 85 / 92  | 54 / 65 / 81 / 88  |
| Keyword (BM25)         | 96 / 96 / 96 / 96  | 19 / 46 / 65 / 65  |
| Hybrid (both)          | 77 / 88 / 92 / 92  | 54 / 77 / 77 / 85  |

Keyword search scored 96% only because the AI-written questions reuse the report's own words. When the questions were reworded it dropped to 19-65%. Meaning-based search held up best, and **retrieving more chunks helped far more than switching search method** (reworded questions: 65% at top-3 vs 88% at top-8).

### 3. Embedding model and query rewriting (fixed 500/50)

| Variant                             | Original (Hit@1/3/5/8) | Reworded (Hit@1/3/5/8) |
| ----------------------------------- | ---------------------- | ---------------------- |
| Local model (baseline)              | 69 / 81 / 85 / 92      | 54 / 65 / 81 / 88      |
| `gemini-embedding-001`              | 65 / 73 / 81 / 92      | 58 / 73 / 77 / 85      |
| Query rewriting only                | 65 / 73 / 73 / 85      | 50 / 73 / 77 / 81      |
| Original + rewritten query combined | 69 / 77 / 85 / 92      | 58 / 69 / 81 / 85      |

Neither Gemini embeddings nor query rewriting gave a clear gain on this test, so the app keeps the free local embedding model.

### 4. Answer quality, number of chunks and prompt (fixed 500/50)

| Setting                   | Original: correct | Reworded: correct | Faithful | "I don't know" |
| ------------------------- | ----------------- | ----------------- | -------- | -------------- |
| Top-3, first prompt       | 24/26 (92%)       | 24/26 (92%)       | 29-30/30 | 4/4            |
| Top-5, first prompt       | 24/26 (92%)       | 23/26 (88%)       | 28-30/30 | 4/4            |
| **Top-5, revised prompt** | 24/26 (92%)       | **26/26 (100%)**  | 30/30    | 4/4            |

Retrieving 5 chunks instead of 3 did not improve answers by itself. The model was too cautious, answering "I don't know" when the context used different wording from the question. Telling it to judge by meaning (while still refusing when the information is truly missing) fixed those cases without breaking the 4 unanswerable questions.

## Final configuration

Fixed 500-character chunks with 50 overlap, local embedding model, top-5 chunks, revised grounded prompt.

## Limitations

- **Small test set:** 26 answerable questions on one document. One question is about 4 percentage points, so differences of 1-2 questions are noise.
- **AI-generated questions and AI grading:** the grader is a lite model and makes mistakes (for example it sometimes marks "I don't know" as unfaithful). Failures were read by hand; some "problem answers" were grader errors.
- **Prompt tuned on the test questions:** the revised prompt was written after looking at failures on this same set, so its 100% is optimistic.
- **Abbreviations and rare names** (for example "ML", "ICTAI") are a known weak spot for the small embedding model.
- **Text only:** charts, tables and scanned pages are not read.
- **English only:** Hindi and other languages are untested.
- Free-tier Gemini limits (requests per minute and per day) slow the evaluation scripts.

## Possible next steps

Read charts and tables with Gemini's image input, support Word/PowerPoint files, test multilingual embeddings on Hindi documents, and add automated tests.
