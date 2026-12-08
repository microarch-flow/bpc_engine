"""Construct serializable structure views. Edges describe logical data dependencies."""
from collections.abc import Sequence


def node(
    id: str, label: str, kind: str, detail: str, *,
    shape: str = "", title: str = "", formula: str = "",
    categories: Sequence[str] = (), target: str = "", stage: str = "",
    show_shape: bool = True,
) -> dict:
    return {
        "id": id, "label": label, "kind": kind, "title": title or label,
        "detail": detail, "shape": shape, "formula": formula,
        "categories": list(categories), "target": target, "stage": stage,
        "show_shape": show_shape,
    }


def module(id: str, title: str, summary: str, nodes: Sequence[dict], edges: Sequence) -> dict:
    return {"id": id, "title": title, "summary": summary, "nodes": list(nodes),
            "edges": [list(edge) for edge in edges]}
