# Smart Document Assistant

A retrieval-augmented generation (RAG) pipeline built from scratch in Python. You give it a PDF, ask a question in plain English, and it answers using only the document, with numbered citations and page numbers. If the document does not contain the answer, it says so instead of guessing.

The retrieval layer is **hybrid search**: BM25 keyword search and vector search, fused with Reciprocal Rank Fusion (RRF). I wrote the chunker, BM25, the inverted index and the RRF fusion myself, then measured every design choice on a labelled question set.

Built and tested on a 27-page set of Data Science exam notes (CSE-358).

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (run once)"]
        A[PDF] --> B[loader.py<br/>one Document per page]
        B --> C[build_all.py<br/>1200-char chunks, overlap 200]
        C --> D[vector_store.py<br/>embeddings into Qdrant]
        C --> E[bm25_index.py<br/>inverted index]
    end
    subgraph Query["Query (every question)"]
        Q[question] --> H[hybrid.py]
        H --> K[BM25 branch<br/>stopwords removed]
        H --> V[Vector branch<br/>original question]
        K --> R[RRF fusion, k=60]
        V --> R
        R --> G[generate.py<br/>LangChain + Groq LLM]
        G --> O[answer with citations]
    end
```

1. **Load and chunk.** `loader.py` reads the PDF page by page and keeps the page number. `build_all.py` splits pages into 1200-character chunks with 200 characters of overlap (LangChain `RecursiveCharacterTextSplitter`), giving 89 chunks.
2. **Index.** Each chunk is embedded with `all-MiniLM-L6-v2` (384 dimensions) and stored in a local Qdrant collection (cosine distance). A separate in-memory BM25 inverted index is built from the same chunks.
3. **Retrieve.** Both searches run over all chunks. BM25 gets the question with stopwords removed, and the vector search gets the original question. RRF merges the two rankings with `score = sum of 1 / (60 + rank)`. It uses ranks only, so BM25 scores and cosine scores never need to be compared.
4. **Generate.** The top 4 chunks are numbered and passed to a LangChain chain (`prompt | ChatGroq | StrOutputParser`, temperature 0). The prompt allows only the numbered sources, requires `[n]` citations, and requires the exact reply `I can't find this in the document.` when the answer is missing. Only sources the answer actually cites are returned.

After warm-up, one hybrid retrieval takes about 0.01 s.

## Tech stack

Python 3.13, LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-groq`), Qdrant (local mode), sentence-transformers, pypdf, Groq API (`openai/gpt-oss-120b`), NumPy.

## Project structure

| File | What it does |
|---|---|
| `loader.py` | `load_pages(path)`: one LangChain Document per PDF page, with 1-based page metadata |
| `build_all.py` | `build_chunks(path, chunk_size, chunk_overlap)`; run it as a script to build the Qdrant index |
| `vector_store.py` | Qdrant collection: `build_index(docs)` and `search(query, k)` |
| `bm25_index.py` | `BM25Index`: precomputed term counts, lengths and postings; `search(query, k)` |
| `query_clean.py` | `clean_query(query)`: removes question words before the BM25 search |
| `hybrid.py` | `rrf(rankings, k=60)` and `hybrid_search(query, index, first_k)` |
| `retriever.py` | `retrieve(query, k=4)`: the retrieval entry point used by the generator |
| `generate.py` | Prompt, LangChain chain and `answer(question, k=4)` |
| `ask.py` | Command-line interface |
| `eval_set.py` | 30 questions with gold phrases and a type (same, para, vague) |
| `evaluate.py` | hit@k and MRR for BM25, vector, hybrid and hybrid + rerank |
| `reranker.py` | Cross-encoder reranker (experiment, off by default) |
| `chunk_experiment.py` | Compares chunk sizes 1200, 800, 500 and 300 |
| `chunker.py`, `keyword_search.py`, `bm25.py`, `vector_search.py`, `load_pdf.py` | My first from-scratch versions, kept as baselines. `bm25.py` is the slow reference implementation that `bm25_index.py` is tested against |

## Setup

```bash
git clone <this repo>
cd smart-doc-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (it is in `.gitignore`; never commit it):

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Get a free key at console.groq.com. Set the `PDF` path at the top of `build_all.py` to your own PDF.

## Usage

```bash
python build_all.py                      # build the index once
python ask.py "what do you mean by SMOTE?"
python ask.py --full "what is MNAR?"     # show the full text of each cited source
python evaluate.py                       # retrieval metrics
python chunk_experiment.py               # chunk-size comparison
```

Example output:

```
Q: why is it wrong to augment data before splitting into train and test?
<answer with [n] citations>
  [1] page 8: ...
```

A question the document cannot answer returns `I can't find this in the document.` with no sources.

`evaluate.py` and `chunk_experiment.py` use gold phrases written for the CSE-358 notes, so they only work with that PDF. For another PDF, write a new `eval_set.py`.

## Evaluation

**Method.** A chunk counts as relevant to a question if it contains one of that question's gold phrases (compared case-insensitively, ignoring whitespace). I measure:

- **hit@k:** the fraction of questions with a relevant chunk in the top k results.
- **MRR:** the mean of 1 / (rank of the first relevant chunk).

k = 4 matters most, because the LLM sees 4 chunks. The set has 30 questions (15 same-words, 11 paraphrased, 4 vague). 26 were drafted with AI assistance after reading the PDF, and 4 are my own. Each question is worth 3.3 percentage points.

**Retrieval comparison**

| Retriever | hit@1 | hit@4 | hit@10 | hit@30 | MRR |
|---|---|---|---|---|---|
| BM25 | 0.40 | 0.77 | 0.90 | 0.97 | 0.572 |
| Vector | 0.33 | 0.80 | 0.93 | 0.97 | 0.543 |
| **Hybrid (RRF)** | **0.50** | **0.90** | 0.90 | 0.97 | **0.647** |
| Hybrid + cross-encoder rerank | 0.47 | 0.90 | 0.90 | 0.97 | 0.646 |

hit@4 by question type:

| Retriever | paraphrased (11) | same words (15) | vague (4) |
|---|---|---|---|
| BM25 | 9 | 12 | 2 |
| Vector | 9 | 13 | 2 |
| Hybrid | 9 | 14 | 4 |
| Hybrid + rerank | 10 | 15 | 2 |

**What I learned**

- **Hybrid beats both single methods** at hit@1, hit@4 and MRR: 27 of 30 questions have a relevant chunk in the top 4, against 24 for vector and 23 for BM25.
- **The cross-encoder reranker did not help overall.** It fixed a few specific questions but pushed broad questions down ("how is data cleaning done?" from rank 4 to 14). It also adds about 0.2 s per query, so hybrid search stays the default. My guess is that the model prefers detailed passages over overview chunks. I have not tested that.
- **Stopword removal matters for BM25.** Without it, words like "what" and "mean" pulled in unrelated chunks. The vector search keeps the full question.

**Chunk-size experiment.** Same 30 questions, rebuilt at four sizes. The "equal context" columns compare at the same amount of text shown to the LLM (about 4800 characters: k = 4, 6, 10, 16).

| Chunk size | Chunks | Hybrid hit@4 | Hybrid equal context | Vector equal context | BM25 equal context |
|---|---|---|---|---|---|
| 1200 | 89 | 0.90 | 0.90 | 0.80 | 0.77 |
| 800 | 131 | 0.87 | 0.87 | 0.90 | 0.83 |
| 500 | 202 | 0.73 | 0.93 | 0.97 | 0.80 |
| 300 | 341 | 0.63 | 0.83 | 0.87 | 0.73 |

- At a fixed k = 4, smaller chunks are clearly worse, because the LLM sees less text.
- At equal context, the sizes are within one or two questions of each other, so there is no clear winner. I kept 1200 / 200.
- Vector search gets better with small chunks, and BM25 gets worse. At size 300 hybrid no longer beats vector alone, because equal-weight RRF lets the weaker BM25 drag the fusion down.

## Limitations

- **Small evaluation.** 30 questions on one document. Differences of one or two questions are noise, and most questions were written after reading the PDF, so their wording overlaps with it.
- **Retrieval only.** The metrics check that the right chunk is found, not that the generated answer is correct or faithful to it.
- **One known miss.** "How does a program follow links from page to page automatically?" (the document says "web crawler ... following hyperlinks") is outside hybrid's top 30, even though vector search alone ranks it 12th.
- **One PDF at a time.** The index is rebuilt for a single document.
- **Groq free tier.** Rate limits are small, so heavy use can be throttled.

## Roadmap

- Streamlit chat interface
- Answer-quality (faithfulness) check
- Upload your own PDF, with several documents in one index
- Parent-document retrieval: search small chunks, return the larger chunk to the LLM
- FastAPI endpoint
- Docker and deployment with Qdrant in server mode
