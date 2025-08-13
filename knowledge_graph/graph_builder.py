from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import pandas as pd


def _to_safe_str(value) -> str:
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value) if value is not None else ""


def _title_case_type(name: str) -> str:
    parts = [p for p in name.replace("-", "_").split("_") if p]
    return "".join(s.capitalize() for s in parts) if parts else name.capitalize()


SELF_REFERENCE_RELATION_NAMES = {
    "manager",
    "parent",
    "supervisor",
    "owner",
    "creator",
    "spouse",
    "sibling",
    "friend",
}


def _infer_target_type(relation_name: str, entity_type: str) -> str:
    if relation_name.lower() in SELF_REFERENCE_RELATION_NAMES:
        return entity_type
    return _title_case_type(relation_name)


def build_graph_from_csv(
    csv_path: str | Path,
    entity_type: str,
    id_column: str,
    relation_map: Optional[Dict[str, str]] = None,
    text_columns: Optional[List[str]] = None,
    drop_na_ids: bool = True,
) -> nx.MultiDiGraph:
    """Build a typed multi-directed graph from a single CSV file.

    - One node per row, id is f"{entity_type}:{raw_id}"
    - For columns ending with `_id` (excluding the primary id column), create an edge
      from the row node to a target node. Target node type is inferred from the column
      name, or provided via relation_map.
    - All other columns are stored as node properties.
    """
    csv_path = Path(csv_path)
    # Read all as strings to avoid float-int coercion like 3.0
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)

    if id_column not in df.columns:
        raise ValueError(f"id_column '{id_column}' not found in CSV columns: {list(df.columns)}")

    if drop_na_ids:
        df = df[df[id_column].astype(str).str.strip() != ""].copy()

    graph = nx.MultiDiGraph()
    relation_map = relation_map or {}

    # Determine which columns are used for text description
    if text_columns is None:
        text_columns = [
            c for c in df.columns
            if c != id_column and not c.endswith("_id")
        ]

    for _, row in df.iterrows():
        raw_id = str(row[id_column]).strip()
        if raw_id == "":
            continue

        node_id = f"{entity_type}:{raw_id}"

        # Node properties: include selected text columns
        properties = {c: _to_safe_str(row[c]).strip() for c in text_columns if c in df.columns}
        graph.add_node(
            node_id,
            type=entity_type,
            raw_id=raw_id,
            properties=properties,
        )

        # Edges for *_id columns
        for col in df.columns:
            if col == id_column or not col.endswith("_id"):
                continue
            target_raw = str(row[col]).strip()
            if target_raw == "":
                continue

            relation_name = col[:-3]
            target_type = relation_map.get(col) or _infer_target_type(relation_name, entity_type)
            target_node_id = f"{target_type}:{target_raw}"

            # Ensure target node exists (stub if not in CSV rows)
            if target_node_id not in graph:
                graph.add_node(
                    target_node_id,
                    type=target_type,
                    raw_id=target_raw,
                    properties={},
                )

            graph.add_edge(
                node_id,
                target_node_id,
                type=relation_name,
                source_column=col,
            )

    return graph


def graph_to_json(graph: nx.MultiDiGraph) -> Dict:
    nodes = []
    for node_id, data in graph.nodes(data=True):
        nodes.append({
            "id": node_id,
            "type": data.get("type"),
            "raw_id": data.get("raw_id"),
            "properties": data.get("properties", {}),
        })

    edges = []
    for source, target, data in graph.edges(data=True):
        edges.append({
            "source": source,
            "target": target,
            "type": data.get("type"),
            "source_column": data.get("source_column"),
        })

    return {
        "nodes": nodes,
        "edges": edges,
    }


def save_graph_json(graph: nx.MultiDiGraph, path: str | Path) -> None:
    payload = graph_to_json(graph)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_graph_json(path: str | Path) -> nx.MultiDiGraph:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    graph = nx.MultiDiGraph()
    for n in data.get("nodes", []):
        graph.add_node(
            n["id"],
            type=n.get("type"),
            raw_id=n.get("raw_id"),
            properties=n.get("properties", {}),
        )
    for e in data.get("edges", []):
        graph.add_edge(
            e["source"],
            e["target"],
            type=e.get("type"),
            source_column=e.get("source_column"),
        )
    return graph
