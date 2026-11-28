# Multimodal Knowledge Agent

A local multimodal RAG (Retrieval-Augmented Generation) and visual question-answering application built with **LangGraph**, **Qwen2.5-VL**, **FAISS**, **BM25**, and **Gradio**. It ingests technical PDFs, indexes both text and diagrams/charts, routes incoming questions to the right modality, and produces grounded answers with page citations and visual evidence.

---

## What It Can Do

- **PDF Ingestion & Visual Captioning**: Parses technical PDFs into text chunks and extracted images/diagrams, then generates detailed descriptions of every diagram using `Qwen2.5-VL-3B-Instruct`.
- **Hybrid Multimodal Retrieval**: Combines dense text embeddings (`BAAI/bge-small-en-v1.5`), sparse keyword search (`BM25`), and visual embeddings (`CLIP`) with Reciprocal Rank Fusion (RRF) so both text and diagrams are accurately retrieved.
- **Intelligent Query Routing**: Classifies each question as `text`, `visual`, or `multimodal` using a trained `QueryRouter` (`scikit-learn` + `joblib`) before retrieval.
- **Self-Correcting LangGraph Agent**: Grades retrieved evidence, broadens the query and retries if evidence is insufficient, inspects relevant diagrams with `VisualQA`, and synthesizes a grounded answer with inline `[Page X]` citations.
- **Interactive Gradio UI**: Upload PDFs, trigger ingestion/indexing, ask questions, inspect the LangGraph execution trace, and view cited diagrams in a gallery.

---

## Architecture & Flow

### 1. Ingestion & Indexing Flow
1. **PDF Parsing** (`PDFParser`): Extracts text chunks and images/figures from each page into `data/processed/`.
2. **Diagram Captioning** (`ImageCaptioner`): Runs `Qwen2.5-VL-3B-Instruct` on each extracted image to produce structured descriptions (labels, components, relationships).
3. **Vector & Keyword Indexing** (`MultimodalVectorStore`):
   - Embeds text chunks and image captions with `TextEmbedder` (`BAAI/bge-small-en-v1.5`) into a FAISS text index + BM25 index.
   - Embeds images with `VisualEmbedder` (`openai/clip-vit-base-patch32`) into a FAISS visual index.
   - Saves indexes under `artifacts/indexes/` and the query router under `artifacts/classifier/`.

### 2. Question-Answering Flow (`MultimodalKnowledgeAgent`)
1. **`route_query`**: Classifies the query as `text`, `visual`, or `multimodal`.
2. **`retrieve_evidence`**: Searches the hybrid text+BM25 index and/or the fused CLIP+caption visual index.
3. **`grade_evidence`**: Checks if enough evidence was found; if not, **`broaden_query`** rewrites the query and retries retrieval.
4. **`analyze_visuals`** *(for `visual` / `multimodal`)*: Passes the top retrieved diagrams and text context to `VisualQA` (`Qwen2.5-VL-3B-Instruct`).
5. **`synthesize_answer`**: Generates the final grounded response with page citations and returns the cited diagrams.

---

## Models Used

| Role | Model | Device | Notes |
| --- | --- | --- | --- |
| Vision-Language (Captioning, Visual QA, Synthesis) | `Qwen/Qwen2.5-VL-3B-Instruct` | CUDA GPU | 4-bit NF4 quantization by default (`bitsandbytes`), ideal for 6 GB+ VRAM |
| Text Embeddings | `BAAI/bge-small-en-v1.5` | CUDA GPU (auto-fallback CPU) | Dense passage & caption retrieval |
| Visual Embeddings | `openai/clip-vit-base-patch32` | CUDA GPU (auto-fallback CPU) | Image-text similarity for diagrams |

Models are downloaded automatically on first run and cached globally in `~/.cache/huggingface/hub/` (e.g., `C:\Users\<User>\.cache\huggingface\hub\` on Windows).

---

## Requirements

- Windows (with `pyproject.toml` configured for PyTorch CUDA 12.8)
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA support and up-to-date NVIDIA driver
- Internet connection on first run to download Hugging Face models

---

## Setup

Clone the repository and sync dependencies with `uv`:

```powershell
git clone <your-repo-url>
cd multimodal_knowledge_agent
uv sync
```

---

## How to Run

### 1. Launch the Gradio Web UI (Recommended)

```powershell
uv run multimodal-knowledge-agent
```

Or run the module directly:

```powershell
uv run python -m multimodal_knowledge_agent.app.gradio_ui
```

Open `http://127.0.0.1:7860` in your browser.

### 2. Ingest a PDF via CLI (Optional)

```powershell
uv run python scripts/ingest.py --pdf path\to\document.pdf --load-in-4bit
```

### Environment Variables

- `LOAD_IN_4BIT=false` — Disable 4-bit quantization (requires more VRAM):
  ```powershell
  $env:LOAD_IN_4BIT="false"
  uv run multimodal-knowledge-agent
  ```
- `GRADIO_SERVER_PORT` / `GRADIO_SERVER_NAME` — Override host/port if needed.

---

## Project Structure

```text
multimodal_knowledge_agent/
├── scripts/
│   └── ingest.py                  # CLI PDF ingestion & indexing script
├── src/multimodal_knowledge_agent/
│   ├── agent/                     # LangGraph state & workflow (graph.py, state.py)
│   ├── app/                       # Gradio web UI (gradio_ui.py)
│   ├── embeddings/                # BGE text & CLIP visual embedders
│   ├── ingestion/                 # PDF parser & ingestion pipeline
│   ├── retrieval/                 # FAISS + BM25 hybrid vector store
│   ├── routing/                   # Query modality classifier
│   ├── schemas/                   # Pydantic document schemas
│   └── vision/                    # Qwen2.5-VL loader, captioner, and VisualQA
├── data/                          # Raw & processed PDFs/images
├── artifacts/                     # Saved FAISS indexes & query router
├── pyproject.toml                 # Dependencies, CUDA index, and CLI entry point
└── README.md
```
