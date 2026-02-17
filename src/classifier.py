from typing import List, Optional
import joblib
import os

from sklearn.linear_model import LogisticRegression
from .embeddings import VectorStore


class GoalClassifier:
    def __init__(self, vectorstore: VectorStore, model_path: str = "joblib_model.pkl"):
        self.vs = vectorstore
        self.model_path = model_path
        self.model: Optional[LogisticRegression] = None
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)

    def train(self, texts: List[str], labels: List[str]):
        # Build embeddings for texts and train a simple classifier
        X = self.vs._embed(texts)
        # Map labels to ints
        from sklearn.preprocessing import LabelEncoder

        le = LabelEncoder()
        y = le.fit_transform(labels)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, y)
        # Save (store both classifier and label encoder)
        joblib.dump({"clf": clf, "le": le}, self.model_path)
        self.model = clf
        self._le = le

    def predict(self, text: str) -> Optional[str]:
        if not os.path.exists(self.model_path):
            return None
        obj = joblib.load(self.model_path)
        clf = obj["clf"]
        le = obj["le"]
        x = self.vs._embed([text])
        y = clf.predict(x)
        return le.inverse_transform(y)[0]
