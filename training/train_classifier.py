import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
art = json.loads((ROOT / "data" / "week7_bertopic.json").read_text(encoding="utf-8"))
texts = pd.read_csv(ROOT / "data" / "desi_corpus.csv")["abstract"].astype(str).tolist()
labels = np.array([d["topic"] for d in art["docs"]])
assert len(texts) == len(labels)

emb = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True, show_progress_bar=True)
keep = labels != -1
X, y, idx = emb[keep], labels[keep], np.where(keep)[0]
Xtr, Xtmp, ytr, ytmp, itr, itmp = train_test_split(X, y, idx, test_size=0.4, stratify=y, random_state=42)
Xva, Xte, yva, yte, iva, ite = train_test_split(Xtmp, ytmp, itmp, test_size=0.5, stratify=ytmp, random_state=42)

best_C = max([0.1, 1, 10, 100, 1000],
             key=lambda C: accuracy_score(
                 yva, LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr).predict(Xva)))
clf = LogisticRegression(C=best_C, max_iter=3000).fit(Xtr, ytr)
#clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
classes = clf.classes_
centroids = np.vstack([Xtr[ytr == c].mean(0) for c in classes])
centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def nll(p, yi): return -np.log(p[np.arange(len(yi)), yi] + 1e-12).mean()
def ece(p, yi, bins=10):
    conf, ok = p.max(1), p.argmax(1) == yi
    edges, tot = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): tot += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return tot

yva_i, yte_i = np.searchsorted(classes, yva), np.searchsorted(classes, yte)
grid = np.linspace(0.2, 5, 97)
T = float(min(grid, key=lambda t: nll(softmax(clf.decision_function(Xva) / t), yva_i)))

p_te = softmax(clf.decision_function(Xte) / T)
pred = classes[p_te.argmax(1)]
cent_pred = classes[(Xte @ centroids.T).argmax(1)]
majority = np.full_like(yte, np.bincount(ytr - ytr.min()).argmax() + ytr.min())

# OOD cutoff: 5th percentile of max cosine on held-out real abstracts
cos_in = (Xva @ centroids.T).max(1)
thr = float(np.percentile(cos_in, 5))
offtopic = ["The best way to bake sourdough bread is to keep the starter warm.",
            "The team scored in the final minute to win the championship game.",
            "Interest rates rose again as the central bank fought inflation."]  # add 15+ more
cos_off = (SentenceTransformer("all-MiniLM-L6-v2").encode(offtopic, normalize_embeddings=True) @ centroids.T).max(1)

metrics = {
    "n_docs": int(len(texts)), "n_unassigned_excluded": int((~keep).sum()), "n_topics": int(len(classes)),
    "temperature_fitted": T, "ood_threshold": thr,
    "test_accuracy_logreg": float(accuracy_score(yte, pred)),
    "test_macro_f1_logreg": float(f1_score(yte, pred, average="macro")),
    "test_accuracy_centroid_baseline": float(accuracy_score(yte, cent_pred)),
    "test_accuracy_majority_baseline": float(accuracy_score(yte, majority)),
    "ece_before_scaling": float(ece(softmax(clf.decision_function(Xte)), yte_i)),
    "ece_after_scaling": float(ece(p_te, yte_i)),
    "offtopic_flagged_fraction": float((cos_off < thr).mean()),
}
(ROOT / "training" / "metrics.json").write_text(json.dumps(metrics, indent=2))

ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=classes), display_labels=classes).plot(include_values=False)
plt.savefig(ROOT / "training" / "confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()
conf, ok = p_te.max(1), (pred == yte)
bins = np.linspace(0, 1, 11); mid, acc = [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf > lo) & (conf <= hi)
    if m.any(): mid.append(conf[m].mean()); acc.append(ok[m].mean())
plt.figure(); plt.plot([0, 1], [0, 1], "--"); plt.plot(mid, acc, "o-")
plt.xlabel("Mean confidence"); plt.ylabel("Accuracy"); plt.title("Reliability (test set)")
plt.savefig(ROOT / "training" / "reliability.png", dpi=150, bbox_inches="tight"); plt.close()

wrong = np.where(pred != yte)[0][:5]
(ROOT / "training" / "failures.json").write_text(json.dumps(
    [{"text": texts[ite[i]][:300], "true": int(yte[i]), "pred": int(pred[i]), "conf": float(p_te[i].max())} for i in wrong], indent=2))

joblib.dump({"clf": clf, "T": T, "centroids": centroids, "classes": classes, "ood_threshold": thr}, ROOT / "server" / "model.joblib")
np.save(ROOT / "server" / "doc_emb.npy", emb.astype(np.float16))
(ROOT / "server" / "doc_meta.json").write_text(json.dumps(
    [{"snippet": d["snippet"], "topic": d["topic"]} for d in art["docs"]]))