"""
server/app.py
FastAPI server that serves the topic model and the zero-shot fallback.

Run:  uvicorn app:app --reload --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from inference import TopicInference

app = FastAPI(title="DESI Topic Server", version="1.0")

# CORS — the client runs on a different port, so the browser blocks it otherwise
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Warm the model at startup (loading is slow; do it once)
model = TopicInference()


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=8000)
    temperature: float = Field(0.07, ge=0.01, le=0.5)


class TopicScore(BaseModel):
    topic: int
    label: str
    score: float


class PredictResponse(BaseModel):
    predicted_topic: int
    predicted_label: str
    confidence: float
    top3: list[TopicScore]
    max_cosine: float
    margin_top1_top2: float
    is_confident: bool
    is_out_of_distribution: bool
    zero_shot_fallback: dict | None
    uncertainty_note: str


@app.get("/health")
def health():
    return {"status": "ok", "n_topics": len(model.topic_ids)}


@app.get("/topics")
def topics():
    """Return the full topic catalog so the client can list them."""
    return [
        {"topic": t, "label": l, "prior": float(p)}
        for t, l, p in zip(model.topic_ids, model.labels, model.prior)
    ]


@app.post("/predict_topic", response_model=PredictResponse)
def predict_topic(req: PredictRequest):
    return model.predict(req.text, req.temperature)