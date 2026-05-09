from fastapi import FastAPI, Depends
from sqlalchemy.orm import Session

from database import (
    SessionLocal,
    engine,
    Base
)

from schemas import InputRequest

from services import (
    store_embedding,
    search_similar
)

# Create database tables
Base.metadata.create_all(bind=engine)

# FastAPI app instance
app = FastAPI(
    title="Mini ML Similarity System"
)

# Database dependency
def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()

# Store embeddings endpoint
@app.post("/store")
def store_data(
    request: InputRequest,
    db: Session = Depends(get_db)
):

    result = store_embedding(
        db,
        request.text
    )

    return {
        "message": "Stored successfully",
        "id": result.id
    }

# Search similar endpoint
@app.post("/search")
def search_data(
    request: InputRequest,
    db: Session = Depends(get_db)
):

    results = search_similar(
        db,
        request.text
    )

    return {
        "matches": results
    }