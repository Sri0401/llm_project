from src.embeddings import VectorStore


def test_vectorstore_add_search():
    vs = VectorStore()
    ids = ["1", "2"]
    texts = ["Alice misses deadlines and seeks mentorship.", "Bob automates tasks and helps team efficiency."]
    vs.add_texts(ids, texts)
    res = vs.search("time management mentor", k=2)
    assert isinstance(res, list)
    assert len(res) > 0
