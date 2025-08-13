from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graph_builder import load_graph_json
from .embeddings import embed_texts, normalize_vectors


def _compose_node_text(
	graph,
	node_id: str,
	text_columns_override: Optional[List[str]] = None,
	max_neighbors: int = 20,
) -> str:
	data = graph.nodes[node_id]
	node_type = data.get("type") or "Node"
	props: Dict[str, str] = data.get("properties", {})

	if text_columns_override:
		prop_items = [(k, v) for k, v in props.items() if k in text_columns_override]
	else:
		prop_items = list(props.items())

	prop_str = "; ".join(f"{k}: {v}" for k, v in prop_items if str(v).strip())

	# Basic neighbor summary (outgoing edges)
	neighbors = []
	for _, tgt, edata in list(graph.out_edges(node_id, data=True))[:max_neighbors]:
		rel = edata.get("type") or "related_to"
		tgt_type = graph.nodes[tgt].get("type")
		neighbors.append(f"{rel} -> {tgt_type}:{tgt}")
	neighbors_str = "; ".join(neighbors)

	parts = [
		f"Type: {node_type}",
		f"Id: {node_id}",
	]
	if prop_str:
		parts.append(f"Properties: {prop_str}")
	if neighbors_str:
		parts.append(f"Outgoing: {neighbors_str}")
	return "\n".join(parts)


def build_index_artifacts(
	graph_json_path: str | Path,
	output_dir: str | Path,
	model_name: str,
	text_columns: Optional[List[str]] = None,
) -> None:
	graph = load_graph_json(graph_json_path)

	node_ids: List[str] = list(graph.nodes())
	node_texts: List[str] = [
		_compose_node_text(graph, nid, text_columns_override=text_columns)
		for nid in node_ids
	]

	vectors = embed_texts(model_name, node_texts)
	norm_vectors = normalize_vectors(vectors)

	out_dir = Path(output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	# Save vectors
	np.save(out_dir / "vectors.npy", norm_vectors)

	# Save texts
	with (out_dir / "node_texts.jsonl").open("w", encoding="utf-8") as f:
		for nid, text in zip(node_ids, node_texts):
			rec = {"id": nid, "text": text}
			f.write(json.dumps(rec, ensure_ascii=False) + "\n")

	# Save metadata
	id_to_index = {nid: i for i, nid in enumerate(node_ids)}
	metadata = {
		"model": model_name,
		"ids": node_ids,
		"id_to_index": id_to_index,
	}
	with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
		json.dump(metadata, f, ensure_ascii=False, indent=2)
