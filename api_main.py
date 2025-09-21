from fastapi import FastAPI
from pydantic import BaseModel
from rag_pipeline import answer_question

app = FastAPI(title="InfoTech RAG API")

class AskBody(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(body: AskBody):
    return answer_question(body.question)

@app.get("/")
def root():
    return {"message": "Welcome to InfoTech RAG API!", "docs_url": "/docs"}
