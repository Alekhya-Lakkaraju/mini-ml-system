from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session
from models import EmbeddingStore

import numpy as np
import json

# Load local embedding model
model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)

def generate_embedding(text: str):

    embedding = model.encode(text)

    return embedding.tolist()

def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

def store_embedding(db: Session, text: str):

    embedding = generate_embedding(text)

    data = EmbeddingStore(
        input_text=text,
        embedding=json.dumps(embedding)
    )

    db.add(data)
    db.commit()
    db.refresh(data)

    return data

def search_similar(db: Session, query: str):

    query_embedding = generate_embedding(query)

    records = db.query(EmbeddingStore).all()

    results = []

    for record in records:

        stored_embedding = json.loads(
            record.embedding
        )

        score = cosine_similarity(
            query_embedding,
            stored_embedding
        )

        results.append({
            "text": record.input_text,
            "score": round(float(score), 4)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:5]