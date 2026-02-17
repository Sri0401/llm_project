# LLM-powered behavioural summarisation + goal classification (mini-project)

This repository is a small prototype demonstrating:

- A lightweight RAG (retrieval-augmented generation) pipeline using sentence-transformers + FAISS.
- A summarisation pipeline (Hugging Face summarization by default; optional OpenAI path if API key is set).
- Goal classification using embeddings + a simple classifier.
- Simple prompt comparison (template vs few-shot) for prompt-tuning comparison.
- A FastAPI app exposing endpoints for ingestion, retrieval, summarisation and classification.

Quick start
1. Create a Python environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run the FastAPI app:

```powershell
uvicorn src.app:app --reload --port 8000
```

3. Use the endpoints: ingest documents, query, summarise and classify.

Pushing to GitHub
- Initialize a local git repo and push to GitHub (example using gh CLI):

```powershell
git init
git add .
git commit -m "Initial project"
# Create a repo and push (interactive):
gh repo create <your-org-or-username>/llm-behavioural-summaries --public --source=. --remote=origin --push
```

Notes
- The project defaults to local Hugging Face models. If you provide OPENAI_API_KEY in env, the LLM backend can call OpenAI instead (optional).

Free services & plagiarism policy
- This prototype uses only free, open-source models (Hugging Face and sentence-transformers) and a local FAISS index. No paid APIs or commercial LLM endpoints are required to run the default pipeline.
- The default summarisation in the RAG pipeline is extractive and citation-aware: summaries are built from sentences taken directly from retrieved source documents and each sentence includes a source id. This reduces AI hallucination and helps avoid un-attributed rewriting (AI plagiarism). An optional abstractive summarizer is included but disabled by default; if used, please ensure any usage aligns with your data and licensing requirements.
