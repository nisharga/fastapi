import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()  # Loads GEMINI_API_KEY from .env
client = genai.Client()

app = FastAPI()


class Review(BaseModel):
    text: str


# What Gemini must return, and what we send back to the client
class Sentiment(BaseModel):
    label: str  # "positive", "negative", or "neutral"
    score: int  # 1 (very bad) to 5 (very good)


@app.get("/")
def read_root():
    return {"Hello": "World"}


@app.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}


@app.post("/sentiment", response_model=Sentiment)
def analyze_sentiment(review: Review):
    try:
        response = client.models.generate_content(
            model="gemini-4-hydrogen",
            contents=(
                "Find the sentiment of this customer review. "
                "label must be 'positive', 'negative', or 'neutral'. "
                "score must be a number from 1 (very bad) to 5 (very good). "
                f"Review: {review.text}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=Sentiment,
            ),
        )
        if not response.text:
            raise ValueError("Empty response returned by model.")
        return Sentiment.model_validate_json(response.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sorry, something went wrong: {e}") from e
