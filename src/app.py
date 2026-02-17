from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from .embeddings import VectorStore
from .llm_backend import LLMBackend
from .rag import RAG
from .classifier import GoalClassifier
from .prompt_compare import PromptCompare


class IngestItem(BaseModel):
    id: str
    text: str


class QueryRequest(BaseModel):
    query: str
    k: Optional[int] = 4


class SummarizeRequest(BaseModel):
    query: str
    k: Optional[int] = 4


class ClassifyRequest(BaseModel):
    text: str


class CompareRequest(BaseModel):
    text: str


app = FastAPI(title="LLM behavioural summarisation + goal classification")


# Create global components at startup
vs = VectorStore()
llm = LLMBackend()
rag = RAG(vs, llm)
classifier = GoalClassifier(vs)
pc = PromptCompare(llm)


@app.post("/ingest")
def ingest(item: IngestItem):
    try:
        vs.add_texts([item.id], [item.text])
        return {"ok": True, "id": item.id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
def query(req: QueryRequest):
    return {"results": rag.retrieve(req.query, k=req.k)}


@app.post("/summarize")
def summarize(req: SummarizeRequest):
    summary = rag.generate_summary(req.query, k=req.k)
    return {"summary": summary}


@app.post("/classify")
def classify(req: ClassifyRequest):
    res = classifier.predict(req.text)
    return {"label": res}


@app.post("/compare")
def compare(req: CompareRequest):
    out = pc.compare(req.text)
    return out
