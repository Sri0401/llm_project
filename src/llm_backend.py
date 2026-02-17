from typing import List, Optional
from transformers import pipeline


class LLMBackend:
    """A small wrapper that uses a local Hugging Face summarization pipeline by default.

    Important: this project uses free/open-source models only by default. There is no
    built-in use of paid APIs. The `chat_llm` method is a lightweight local fallback
    that calls the summarizer pipeline — it does not call any external paid API.
    """

    def __init__(self, summarizer_model: str = "facebook/bart-large-cnn"):
        # Note: users can change the summarizer model to any HF model they have locally.
        self.summarizer = pipeline("summarization", model=summarizer_model)

    def summarize(self, texts: List[str], max_length: int = 150, min_length: int = 40) -> str:
        """Abstractive summarizer using local HF model. Not used by default for final summaries
        because extractive, citation-aware summaries are preferred to avoid un-attributed rewriting.
        """
        doc = "\n\n".join(texts)
        res = self.summarizer(doc, max_length=max_length, min_length=min_length, do_sample=False)
        return res[0]["summary_text"]

    def chat_llm(self, prompt: str, model: Optional[str] = None) -> str:
        """A small local fallback that summarizes the prompt text. This does not call any
        external/paid API — it runs the local summarizer pipeline.
        """
        return self.summarize([prompt], max_length=120, min_length=30)
