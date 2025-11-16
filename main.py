from fastapi import FastAPI
from sentence_transformers import SentenceTransformer

app = FastAPI()
model = SentenceTransformer("BAAI/bge-m3")

@app.post("/embed")
async def embed(payload: dict):
    texts = payload.get("texts", [])
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    return {"embeddings": embeddings}