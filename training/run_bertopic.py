import json
import pandas as pd
import numpy as np
from umap import UMAP
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer

from pathlib import Path
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
csv_path = ROOT / "data" / "desi_corpus.csv"
#csv_path = Path(__file__).resolve().parent / "desi_corpus.csv"
df = pd.read_csv(csv_path)
docs = df["abstract"].astype(str).tolist()

# 1. Fit
vectorizer = CountVectorizer(stop_words="english", min_df=1, ngram_range=(1, 2))
topic_model = BERTopic(
    embedding_model="all-MiniLM-L6-v2",
    vectorizer_model=vectorizer,
    umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                    metric="cosine", random_state=42),

   
    hdbscan_model=HDBSCAN(min_cluster_size=15, min_samples=1),
    #hdbscan_model=None,   # BERTopic fills in its default HDBSCAN
    calculate_probabilities=False,
    verbose=True,
)
topics, _ = topic_model.fit_transform(docs)
topics = np.asarray(topics)

# 2. Topic info
topic_info = topic_model.get_topic_info()
topics_out = []
for _, row in topic_info.iterrows():
    tid = int(row["Topic"])
    words = [(w, float(s)) for w, s in topic_model.get_topic(tid)][:10]
    topics_out.append({
        "topic": tid,
        "label": row["Name"].split("_", 1)[-1].replace("_", " "),
        "count": int(row["Count"]),
        "words": words,
    })

# 3. Embeddings -> 2D, per document and per topic
umap2 = UMAP(n_neighbors=15, n_components=2, min_dist=0.1,
             metric="cosine", random_state=42)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
emb = embedding_model.encode(docs, show_progress_bar=True)
#emb = topic_model.embeddings_
xy_docs = umap2.fit_transform(emb)

docs_out = []
for i, (d, t) in enumerate(zip(docs, topics)):
    docs_out.append({
        "snippet": d[:140] + ("…" if len(d) > 140 else ""),
        "topic": int(t),
        "x": float(xy_docs[i, 0]),
        "y": float(xy_docs[i, 1]),
    })

topic_coords = []
for _, row in topic_info.iterrows():
    tid = int(row["Topic"])
    members = xy_docs[topics == tid]
    if len(members) == 0:
        continue
    topic_coords.append({
        "topic": tid,
        "label": row["Name"].split("_", 1)[-1].replace("_", " "),
        "count": int(row["Count"]),
        "x": float(members[:, 0].mean()),
        "y": float(members[:, 1].mean()),
    })

# 4. Params block the loader reads
n_unassigned = int((np.array(topics) == -1).sum())
artifact = {
    "params": {
        "embedding": "all-MiniLM-L6-v2",
        "umap": {"n_neighbors": 15, "n_components": 5},
        "hdbscan": {"min_cluster_size": 15},
        "n_topics": int(len([t for t in topics_out if t["topic"] != -1])),
        "n_unassigned": n_unassigned,
    },
    "corpus": {
        "name": "DESI arXiv abstracts",
        "n_docs": len(docs),
    },
    "topics": topics_out,
    "topic_coords": topic_coords,
    "docs": docs_out,
}

output_path = ROOT / "data" / "week7_bertopic.json"
#output_path = Path(__file__).resolve().parent / "week7_bertopic.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(artifact, f, indent=1, ensure_ascii=False)

print(f"Wrote week7_bertopic.json — "
      f"{artifact['params']['n_topics']} topics, "
      f"{n_unassigned} unassigned out of {len(docs)} docs.")