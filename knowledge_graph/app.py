from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel

from .retriever import query_index


class QueryRequest(BaseModel):
	query: str
	k: int = 5


app = FastAPI(title="Knowledge Graph RAG API")

INDEX_DIR = Path("artifacts")
GRAPH_JSON = Path("artifacts/graph.json")


@app.post("/query")
async def query(req: QueryRequest) -> Dict[str, Any]:
	return query_index(index_dir=INDEX_DIR, graph_json_path=GRAPH_JSON, query=req.query, k=req.k)
