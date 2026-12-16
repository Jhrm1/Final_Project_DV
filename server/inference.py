"""
server/inference.py
Loads the HW7 BERTopic artifact and a Hugging Face zero-shot pipeline.
Returns a topic prediction plus an honest uncertainty block.
"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
ARTIFACT = DATA / "week7_bertopic.json"
CORPUS = DATA / "desi_corpus.csv"


class TopicInference:
    def __init__(self, temperature: float = 0.07):
        self.temperature = temperature
        art = json.loads(ARTIFACT.read_text(encoding="utf-8"))

        self.topics = [t for t in art["topics"] if t["topic"] != -1]
        self.topic_ids = [t["topic"] for t in self.topics]
        self.labels = [t["label"] for t in self.topics]
        self.docs = art["docs"]

        # Embed the training snippets once to build topic centroids
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        snippets = [d["snippet"] for d in self.docs]
        emb = self.model.encode(snippets, show_progress_bar=False)

        self.centroids = np.vstack([
            emb[np.array([d["topic"] == tid for d in self.docs])].mean(axis=0)
            for tid in self.topic_ids
        ])

        # Corpus-level distribution: how often each topic appears in training.
        # Used to detect out-of-distribution text via a simple likelihood check.
        counts = np.array([sum(1 for d in self.docs if d["topic"] == tid)
                           for tid in self.topic_ids], dtype=float)
        self.prior = counts / counts.sum()

        # Hugging Face zero-shot fallback — optional, loaded lazily
        self._zs = None

    # ---------- zero-shot fallback ----------
    def _load_zero_shot(self):
        if self._zs is None:
            from transformers import pipeline
            self._zs = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1,
            )
        return self._zs

    def zero_shot(self, text: str, candidate_labels: list[str]) -> dict:
        zs = self._load_zero_shot()
        out = zs(text, candidate_labels, multi_label=False)
        return {
            "labels": out["labels"],
            "scores": [float(s) for s in out["scores"]],
        }

    # ---------- main prediction ----------
    def predict(self, text: str, temperature: float | None = None) -> dict:
        T = temperature or self.temperature

        vec = self.model.encode([text], show_progress_bar=False)
        sims = cosine_similarity(vec, self.centroids)[0]

        scaled = sims / T
        scaled -= scaled.max()
        probs = np.exp(scaled)
        probs /= probs.sum()

        order = np.argsort(probs)[::-1]
        top_id = self.topic_ids[order[0]]
        top_label = self.labels[order[0]]
        top_prob = float(probs[order[0]])
        second_prob = float(probs[order[1]]) if len(order) > 1 else 0.0

        # Out-of-distribution heuristic:
        # the top cosine similarity to any centroid below 0.35 is a strong
        # signal the text is not a DESI abstract.
        max_cos = float(sims.max())
        ood = max_cos < 0.35

        # Margin between top-1 and top-2: a tie means the text is ambiguous.
        margin = top_prob - second_prob
        ambiguous = margin < 0.10

        # Zero-shot fallback for OOD text
        fallback = None
        if ood:
            fallback = self.zero_shot(
                text,
                ["astronomy", "physics", "biology", "finance",
                 "sports", "politics", "other"],
            )

        return {
            "predicted_topic": top_id,
            "predicted_label": top_label,
            "confidence": top_prob,
            "top3": [
                {"topic": self.topic_ids[i],
                 "label": self.labels[i],
                 "score": float(probs[i])}
                for i in order[:3]
            ],
            "max_cosine": max_cos,
            "margin_top1_top2": margin,
            "is_confident": bool(top_prob > 0.55 and not ambiguous),
            "is_out_of_distribution": bool(ood),
            "zero_shot_fallback": fallback,
            "uncertainty_note": (
                "This score is a temperature-scaled softmax over cosine "
                "similarity between the input embedding and each topic's "
                "centroid. It is a relative similarity score, not a calibrated "
                "probability. A low margin means two topics are nearly tied "
                "(ambiguous text). A max cosine below 0.35 means the text is "
                "unlike anything in the DESI training corpus — treat the topic "
                "as unreliable and read the zero-shot fallback instead."
            ),
        }