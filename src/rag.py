from typing import List
from .embeddings import VectorStore
from .llm_backend import LLMBackend
import re
import numpy as np


def _split_sentences(text: str) -> List[str]:
    # Very small sentence splitter; can be improved with spacy if desired.
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class RAG:
    def __init__(self, vectorstore: VectorStore, llm: LLMBackend):
        self.vs = vectorstore
        self.llm = llm

    def retrieve(self, query: str, k: int = 4) -> List[dict]:
        return self.vs.search(query, k=k)

    def generate_summary(self, query: str, k: int = 4, top_sentences: int = 6) -> str:
        """Produce an extractive, citation-aware summary built from sentences pulled
        directly from the top retrieved documents. Each selected sentence is followed
        by a source marker `[source:id]` so the origin is clear — this reduces
        hallucination and helps avoid un-attributed rewriting.

        This method intentionally avoids abstractive LLM generation by default.
        """
        docs = self.retrieve(query, k=k)
        sent_list = []  # tuples (sentence, source_id)
        for d in docs:
            text = d.get("text")
            src = d.get("id")
            if not text:
                continue
            sents = _split_sentences(text)
            for s in sents:
                sent_list.append({"sent": s, "source": src})

        if not sent_list:
            return ""

        # Embed query and candidate sentences and score by cosine similarity
        query_emb = self.vs._embed([query])[0]
        sents = [s["sent"] for s in sent_list]
        sent_embs = self.vs._embed(sents)
        # cosine similarity via inner product (embeddings were normalized in _embed)
        scores = np.dot(sent_embs, query_emb)
        top_idx = np.argsort(-scores)[:top_sentences]

        selected = []
        used = set()
        for idx in top_idx:
            sent = sents[idx]
            if sent in used:
                continue
            used.add(sent)
            selected.append((sent, sent_list[idx]["source"]))

        # Format summary with inline citations
        out_lines = []
        for sent, src in selected:
            out_lines.append(f"{sent} [{src}]")

        return " \n".join(out_lines)
