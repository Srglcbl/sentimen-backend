from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # nanti ganti ke domain frontend spesifik saat production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model sekali saja saat server start, bukan tiap request
classifier = pipeline(
    "text-classification",
    model="srglcbl/sentimen-ecommerce-indobert"
)

class ReviewInput(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "Sentimen API is running"}

@app.post("/predict")
def predict_sentiment(review: ReviewInput):
    result = classifier(review.text)[0]
    return {
        "text": review.text,
        "label": result["label"],
        "confidence": round(result["score"], 4)
    }