"""
api.py — Phase 5: Exposes the JARVIS-NLP pipeline as an HTTP API.

Wraps pipeline.py's process_command() function so any external
system (a future JARVIS front-end, n8n, a Flutter app, etc.) can
send raw text and get back structured routing decisions over HTTP.
"""

from fastapi import FastAPI
from pydantic import BaseModel
from pipeline import process_command

app = FastAPI(
    title="JARVIS-NLP API",
    description="Intent classification + slot extraction + dialogue management for JARVIS commands.",
    version="1.0",
)


class CommandRequest(BaseModel):
    text: str


@app.get("/")
def health_check():
    return {"status": "ok", "service": "JARVIS-NLP API"}


@app.post("/process")
def process(request: CommandRequest):
    results = process_command(request.text)
    return {"input": request.text, "results": results}