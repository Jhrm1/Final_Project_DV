# DESI Topic Finder and Multi-Modality Explorer: Final Project

## 1. What the app does
Paste an abstract or a paragraph, and the app tells you which DESI research theme it
most likely belongs to, and how sure it is. A FastAPI server runs a classifier
(MiniLM sentence embeddings + logistic regression) trained on [N] DESI arXiv abstracts,
using BERTopic's [N] topics as labels. A Streamlit client shows the top three topics, three
uncertainty signals (score, margin between the top two topics, and an out-of-scope check),
the five most similar training abstracts, and the text's approximate place on the topic map.
Four extra tabs explore a 2,000-galaxy DESI sample as context: images, sky map, k-NN network
and redshift histogram. It is meant for students and researchers sorting DESI-related text.

## 2. Where it runs
- Local: server at http://localhost:8000 (docs at /docs), client at http://localhost:8501.
- Deployed: client at [Streamlit Cloud URL], server at [Render URL].
- Deployed setup: on Render, set the root directory to `server`, the build command to
  `pip install -r requirements.txt`, and the start command to
  `uvicorn app:app --host 0.0.0.0 --port $PORT`. On Streamlit Cloud, set the main file to
  `client/app.py` and add `BACKEND_URL = "https://<your-app>.onrender.com"` under Secrets.
- The free Render tier sleeps after about 15 minutes, so the first request can take 30 to 60 seconds.

## 3. What is in the repository
    client/app.py                    Streamlit client (seven tabs; Live Prediction calls the server)
    client/requirements.txt
    server/app.py                    FastAPI endpoints: /predict_topic, /health
    server/inference.py              Loads the model, computes scores and uncertainty signals
    server/model.joblib              Trained classifier, fitted temperature, topic centers, out-of-scope cutoff
    server/doc_emb.npy, doc_meta.json  Training-abstract embeddings and snippets (for nearest abstracts)
    server/week7_bertopic.json       Topic labels (copy of the file in data/)
    server/requirements.txt
    training/train_classifier.py     Trains, evaluates and calibrates the model; writes the files above
    training/run_bertopic.py         Builds the BERTopic topics and the 2D map (HW7)
    training/metrics.json, reliability.png, confusion_matrix.png, failures.json   Evaluation outputs
    training/requirements.txt
    data/desi_corpus.csv             [N] DESI arXiv abstracts (source: [arXiv query/date])
    data/desi_galaxy_sample_hf.csv   2,000 galaxies (RA, Dec, redshift, image URL)
    data/week7_bertopic.json         BERTopic topics and 2D map coordinates
    data/download_multi_modal_data.py  Rebuilds the galaxy sample from Hugging Face
    README.md, slides.pdf

## 4. How to run it locally
Requires Python 3.10 or newer. The trained model files are already committed, so training is optional.

    git clone [repo URL]
    cd [repo folder]

    # Terminal 1: server
    cd server
    python -m venv .venv && source .venv/bin/activate      
    # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app:app --port 8000

    # Terminal 2: client
    cd client
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Open http://localhost:8501 and use the "Live Prediction" tab. The first server start
downloads `all-MiniLM-L6-v2` (about 90 MB), so allow a minute. To retrain, run
`pip install -r training/requirements.txt` and then `python training/train_classifier.py`.
The optional zero-shot fallback (about 1.6 GB download) is off by default; set the
environment variable `ENABLE_ZERO_SHOT=1` before starting the server to turn it on.

## 5. Limits
- Held-out test results ([N] abstracts): accuracy [x]%, macro-F1 [x], against [x]% for a
  nearest-centroid baseline and [x]% for always guessing the most common topic.
- The labels are BERTopic's own clusters, not human annotations, so accuracy measures
  agreement with BERTopic. [N] abstracts that BERTopic left unassigned were excluded.
- The confidence score uses a temperature fitted on held-out DESI abstracts (calibration
  error [x] before, [x] after scaling). It is only reliable for DESI-like text; it is not a probability that the topic is correct for any other input.
- The out-of-scope check flags text whose best cosine match to any topic is below [0.xx]
  (the 5th percentile of real abstracts). It flagged [x] of [N] off-topic test sentences, so off-topic text that shares DESI vocabulary can still slip through.
- A text that spans two topics gets one dominant label; a small margin only warns that it is ambiguous.
- Known failures (see `training/failures.json`): [two or three short examples and why].
- The map position of a new text is approximate, and the nearest-abstract list shows
  similar wording, not proof of the topic.
- Trained on DESI abstracts only; it is not a general-purpose classifier.
- Galaxy images load from an external server and can fail. The galaxy tabs give context
  and are not inputs to the model.

## 6. AI use
I used Perplexity as a coding and writing assistant. It helped me restructure my mid-term
Streamlit app into a client and a server, write the FastAPI inference code, the training and
evaluation script, the uncertainty signals (confidence, margin and out-of-scope check), the
slide deck and video script, and a draft of this README.

My own work: I chose the project question and the DESI topic-finding focus; I collected the
abstracts and ran BERTopic on them in HW7; I built the mid-term galaxy visualizations and the
sample dataset; I ran the training script and retrained it after the first results showed the
classifier doing worse than the nearest-centroid baseline (72.9% vs 84.5%) [confirm: and
tuned the regularization to fix it.

How I checked the AI's work: I ran the server and client locally from a fresh clone,
following this README and tried an in-scope abstract, an ambiguous text and an off-topic
sentence. Testing found problems that I reported and had fixed: blank image slots in the Images
tab, a crash risk in the Network tab, and the original model scoring below its baseline. I
compared every metric in the README and slides with `training/metrics.json`, and the failure
examples with `training/failures.json`. I did not use AI-generated numbers that I could not
trace to those files. The AI wrote code and text, but the data, the decisions, the final
testing and the claims in this README are mine.
