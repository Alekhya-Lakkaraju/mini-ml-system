from sqlalchemy import Column, Integer, Text
from database import Base

class EmbeddingStore(Base):
    __tablename__ = "embeddings"

    id = Column(Integer, primary_key=True, index=True)
    input_text = Column(Text, nullable=False)
    embedding = Column(Text, nullable=False)