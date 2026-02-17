from typing import List, Dict, Optional
import numpy as np

from sentence_transformers import SentenceTransformer
import faiss


class VectorStore:
    """Simple in-memory FAISS-backed vector store with a mapping of ids -> text/metadata.

    NOTE: This is a small prototype. For production use a persistent vector DB.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dim)  # inner product on normalized vectors
        self.id_to_text: Dict[str, str] = {}
        self.ids: List[str] = []

    def _embed(self, texts: List[str]) -> np.ndarray:
        emb = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # normalize for cosine similarity via inner product
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms
        return emb.astype("float32")

    def add_texts(self, ids: List[str], texts: List[str]):
        vectors = self._embed(texts)
        self.index.add(vectors)
        for i, id_ in enumerate(ids):
            self.id_to_text[id_] = texts[i]
            self.ids.append(id_)

    def search(self, query: str, k: int = 4):
        qv = self._embed([query])
        D, I = self.index.search(qv, k)
        results = []
        for idx in I[0]:
            if idx < len(self.ids):
                id_ = self.ids[idx]
                results.append({"id": id_, "text": self.id_to_text.get(id_)})
        return results

    def save(self, index_path: str = "faiss_index.bin", meta_path: str = "embeddings.npy"):
        faiss.write_index(self.index, index_path)
        # Save metadata mapping
        np.save(meta_path, np.array(self.ids, dtype=object), allow_pickle=True)

    def load(self, index_path: str = "faiss_index.bin", meta_path: str = "embeddings.npy"):
        self.index = faiss.read_index(index_path)
        arr = np.load(meta_path, allow_pickle=True)
        self.ids = list(arr)
        # id->text mapping must be restored separately if persisted.
