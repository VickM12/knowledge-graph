from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

from .graph_builder import build_graph_from_csv, save_graph_json
from .indexer import build_index_artifacts
from .retriever import query_index


DEFAULT_MODEL = "all-MiniLM-L6-v2"


def _parse_relation_map(path: Optional[str]):
	if not path:
		return None
	with open(path, "r", encoding="utf-8") as f:
		return json.load(f)


def cmd_build_kg(args: argparse.Namespace) -> None:
	relation_map = _parse_relation_map(args.relation_map)
	text_columns = args.text_columns.split(",") if args.text_columns else None
	graph = build_graph_from_csv(
		csv_path=args.csv,
		entity_type=args.entity_type,
		id_column=args.id_column,
		relation_map=relation_map,
		text_columns=text_columns,
		drop_na_ids=not args.keep_na_ids,
	)
	out_dir = Path(args.output_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	save_graph_json(graph, out_dir / "graph.json")
	print(f"Saved graph to {out_dir / 'graph.json'}")


def cmd_build_index(args: argparse.Namespace) -> None:
	text_columns = args.text_columns.split(",") if args.text_columns else None
	build_index_artifacts(
		graph_json_path=args.graph_json,
		output_dir=args.output_dir,
		model_name=args.model or DEFAULT_MODEL,
		text_columns=text_columns,
	)
	print(f"Built index in {args.output_dir}")


def cmd_query(args: argparse.Namespace) -> None:
	results = query_index(
		index_dir=args.index,
		graph_json_path=args.graph,
		query=args.q,
		k=args.k,
	)
	print(json.dumps(results, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Knowledge graph builder and RAG indexer from CSV")
	sub = parser.add_subparsers(dest="command", required=True)

	p1 = sub.add_parser("build-kg", help="Build a graph from CSV")
	p1.add_argument("--csv", required=True, help="Path to CSV file")
	p1.add_argument("--entity-type", required=True, help="Type name for nodes created from rows")
	p1.add_argument("--id-column", required=True, help="Primary id column name")
	p1.add_argument("--output-dir", required=True, help="Directory to write outputs")
	p1.add_argument("--relation-map", help="JSON mapping of column name to target type, e.g. {\"department_id\": \"Department\"}")
	p1.add_argument("--text-columns", help="Comma-separated list of columns to include in node text; defaults to all non-id, non-*_id columns")
	p1.add_argument("--keep-na-ids", action="store_true", help="Do not drop rows where id column is NA")
	p1.set_defaults(func=cmd_build_kg)

	p2 = sub.add_parser("build-index", help="Build embeddings and index from a graph JSON")
	p2.add_argument("--graph-json", required=True, help="Path to graph.json")
	p2.add_argument("--output-dir", required=True, help="Directory to write index artifacts")
	p2.add_argument("--model", help=f"SentenceTransformer model name (default: {DEFAULT_MODEL})")
	p2.add_argument("--text-columns", help="Comma-separated list of columns to include in node text; overrides stored properties if provided")
	p2.set_defaults(func=cmd_build_index)

	p3 = sub.add_parser("query", help="Query the index and return top-k nodes with small context")
	p3.add_argument("--index", required=True, help="Directory with index artifacts")
	p3.add_argument("--graph", required=True, help="Path to graph.json for context lookups")
	p3.add_argument("--q", required=True, help="Query text")
	p3.add_argument("--k", type=int, default=5, help="Top-k results")
	p3.set_defaults(func=cmd_query)

	return parser


def main(argv: Optional[List[str]] = None) -> None:
	parser = build_parser()
	args = parser.parse_args(argv)
	args.func(args)


if __name__ == "__main__":
	main()
