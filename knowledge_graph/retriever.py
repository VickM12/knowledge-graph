from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .embeddings import embed_texts, normalize_vectors
from .graph_builder import load_graph_json


def _load_index(index_dir: str | Path) -> Dict[str, Any]:
	index_dir = Path(index_dir)
	vectors = np.load(index_dir / "vectors.npy")
	with (index_dir / "metadata.json").open("r", encoding="utf-8") as f:
		metadata = json.load(f)
	# Ensure normalized
	vectors = normalize_vectors(vectors)
	return {"vectors": vectors, "metadata": metadata}


def _top_k_indices(similarities: np.ndarray, k: int) -> List[int]:
	k = max(1, min(k, similarities.shape[0]))
	idx = np.argpartition(-similarities, kth=k - 1)[:k]
	idx = idx[np.argsort(-similarities[idx])]
	return idx.tolist()


def query_index(index_dir: str | Path, graph_json_path: str | Path, query: str, k: int = 5) -> Dict[str, Any]:
	idx = _load_index(index_dir)
	vectors = idx["vectors"]
	metadata = idx["metadata"]
	model_name = metadata["model"]

	q_vec = embed_texts(model_name, [query])
	q_vec = normalize_vectors(q_vec)[0]

	sims = vectors @ q_vec
	top_idx = _top_k_indices(sims, k)

	node_ids = metadata["ids"]
	graph = load_graph_json(graph_json_path)

	results: List[Dict[str, Any]] = []
	for i in top_idx:
		nid = node_ids[i]
		data = graph.nodes[nid]
		neighbors = []
		for _, tgt, edata in list(graph.out_edges(nid, data=True))[:10]:
			neighbors.append({
				"relation": edata.get("type"),
				"target": tgt,
				"target_type": graph.nodes[tgt].get("type"),
			})
		results.append({
			"id": nid,
			"score": float(sims[i]),
			"type": data.get("type"),
			"properties": data.get("properties", {}),
			"neighbors": neighbors,
		})

	return {
		"query": query,
		"k": k,
		"results": results,
	}
