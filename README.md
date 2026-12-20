# Assistant RAG pour les étudiants
Résumé français : assistant documentaire bilingue qui répond à partir de passages retrouvés dans un corpus ouvert sur les LLM, l’IA générative et le RAG.

A compact, traceable retrieval-augmented generation project for students. Every answer is grounded in retrieved corpus passages, cites validated source pages, and refuses when retrieval or context is insufficient.

## Architecture

```mermaid
flowchart LR
  PDFs --> load_documents --> parse_and_preprocess --> chunk_documents --> embed_texts --> Chroma
  Question --> embed_query --> retrieve --> build_prompt --> generate_answer --> Answer
  Chroma --> retrieve
```

The eight stages are implemented in `rag/loading.py`, `rag/parsing.py`, `rag/chunking.py`, `rag/embeddings.py`, `rag/indexing.py`, `rag/retrieval.py`, `rag/augmentation.py`, and `rag/generation.py`. `rag/pipeline.py` connects them.

## Corpus

The five included PDFs are attributed excerpts from English Wikipedia articles under CC BY-SA 4.0. Each has extractable text on every page; the corpus totals 19 pages. Canonical source URLs and retrieval dates are recorded in [data/SOURCES.md](data/SOURCES.md) and `data/sources.json`.

| Document | Pages | License | Canonical source |
|---|---:|---|---|
| Large language model (excerpt) | 3 | CC BY-SA 4.0 | [Wikipedia](https://en.wikipedia.org/wiki/Large_language_model) |
| Generative AI (excerpt) | 4 | CC BY-SA 4.0 | [Wikipedia](https://en.wikipedia.org/wiki/Generative_artificial_intelligence) |
| Retrieval-augmented generation (excerpt) | 4 | CC BY-SA 4.0 | [Wikipedia](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) |
| Transformer (deep learning) (excerpt) | 4 | CC BY-SA 4.0 | [Wikipedia](https://en.wikipedia.org/wiki/Transformer_(deep_learning)) |
| Prompt engineering (excerpt) | 4 | CC BY-SA 4.0 | [Wikipedia](https://en.wikipedia.org/wiki/Prompt_engineering) |

The source pages are licensed under CC BY-SA 4.0; the PDFs include attribution. Source URLs and retrieval details are recorded in `data/SOURCES.md` and `data/sources.json`.

## Install and run

Windows PowerShell:

```powershell
$env:PYTHONUTF8="1"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add your own GROQ_API_KEY (and optionally GROQ_MODEL)
python ingest.py
streamlit run app.py
```

Linux/macOS: create and activate a Python 3.10+ venv, run `pip install -r requirements.txt`, copy `.env.example` to `.env`, and add your own Groq key. Then run `python ingest.py` and `streamlit run app.py`. **The teacher must put their own Groq API key in `.env`; do not publish it.** On first launch the app builds a missing Chroma index automatically.

## Choix techniques

- PyMuPDF extracts text page by page and retains page provenance.
- RecursiveCharacterTextSplitter provides explicit character chunking and overlap.
- `intfloat/multilingual-e5-small` uses the required `passage:` and `query:` prefixes and normalized 384-dimensional embeddings.
- ChromaDB persists an HNSW cosine index locally.
- The official Groq SDK supplies hosted generation with configurable model and automatic retry/fallback.
- `langid` constrains deterministic language detection to English/French; the prompt states the detected response language.
- Optional hybrid retrieval combines dense and BM25 rankings with Reciprocal Rank Fusion. Optional multilingual `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` reranks candidates.
- Plain Python orchestration keeps the eight pipeline functions easy to trace; Streamlit exposes chat, diagnostics, and a pipeline inspector.

## Optional retrieval modes

The sidebar allows BM25/dense hybrid retrieval and multilingual reranking to be enabled independently. These features are optional and do not replace the mandatory dense retrieval pipeline.

## Project layout

`app.py` is the Streamlit interface. `rag/` contains the eight pipeline stages and orchestration. `ingest.py` builds the index. `data/` contains the PDFs and source manifest.

## Known limitations

A cross-encoder reranker adds startup time and model download size when enabled. Groq model availability depends on the account and network. Documents are treated as data, never prompt instructions. No API key is included in public files.
