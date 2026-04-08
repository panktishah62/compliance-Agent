"""Build and export a knowledge graph of document references using NetworkX."""

import json
from pathlib import Path
import networkx as nx
from core.reference import Reference

_TYPE_COLOURS = {
    "circular":        "#4A90D9",
    "regulation":      "#27AE60",
    "act":             "#E74C3C",
    "guideline":       "#F39C12",
    "notification":    "#9B59B6",
    "master_circular": "#1ABC9C",
    "order":           "#E67E22",
    "rule":            "#95A5A6",
    "source":          "#2C3E50",
}

_RELATIONSHIP_STYLES = {
    "amends":      {"color": "#E74C3C", "style": "solid",  "width": 2.5},
    "supersedes":  {"color": "#C0392B", "style": "solid",  "width": 2.5},
    "implements":  {"color": "#27AE60", "style": "dashed", "width": 2.0},
    "clarifies":   {"color": "#F39C12", "style": "dashed", "width": 1.5},
    "pursuant_to": {"color": "#9B59B6", "style": "dotted", "width": 1.5},
    "references":  {"color": "#95A5A6", "style": "solid",  "width": 1.0},
}


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()

    def build(self, source_name: str, references: list[Reference]) -> "KnowledgeGraph":
        self.graph.add_node(source_name, label=source_name, node_type="source",
                            color=_TYPE_COLOURS["source"])
        for ref in references:
            self.graph.add_node(
                ref.ref_id,
                label=ref.title[:60] + ("…" if len(ref.title) > 60 else ""),
                node_type=ref.type,
                color=_TYPE_COLOURS.get(ref.type, "#BDC3C7"),
                pages=ref.pages,
                confidence=ref.confidence,
            )
            style = _RELATIONSHIP_STYLES.get(ref.relationship, _RELATIONSHIP_STYLES["references"])
            self.graph.add_edge(source_name, ref.ref_id,
                                relationship=ref.relationship,
                                pages=ref.pages,
                                context=ref.context[:150],
                                **style)
        return self

    def to_dict(self) -> dict:
        nodes = [{"id": n, **d} for n, d in self.graph.nodes(data=True)]
        edges = [{"source": u, "target": v, **d} for u, v, d in self.graph.edges(data=True)]
        return {"nodes": nodes, "edges": edges,
                "stats": {"total_nodes": self.graph.number_of_nodes(),
                          "total_edges": self.graph.number_of_edges()}}

    def to_json(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)

    def to_graphml(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(self.graph, path)

    def visualise(self, path: str, title: str = "SEBI Reference Graph") -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
        except ImportError:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(18, 12))
        ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
        ax.axis("off")
        pos = (nx.spring_layout(self.graph, seed=42, k=2.5)
               if self.graph.number_of_nodes() <= 30
               else nx.kamada_kawai_layout(self.graph))
        node_colours = [self.graph.nodes[n].get("color", "#BDC3C7") for n in self.graph.nodes()]
        node_sizes = [1800 if self.graph.nodes[n].get("node_type") == "source" else 900
                      for n in self.graph.nodes()]
        labels = {n: self.graph.nodes[n].get("label", n)[:30] for n in self.graph.nodes()}
        nx.draw_networkx_nodes(self.graph, pos, node_color=node_colours,
                               node_size=node_sizes, alpha=0.9, ax=ax)
        nx.draw_networkx_labels(self.graph, pos, labels=labels, font_size=7, ax=ax)
        edge_colours = [self.graph[u][v].get("color", "#95A5A6") for u, v in self.graph.edges()]
        nx.draw_networkx_edges(self.graph, pos, edge_color=edge_colours,
                               arrows=True, arrowsize=15, alpha=0.7, ax=ax)
        legend_handles = [mpatches.Patch(color=c, label=l.replace("_", " ").title())
                          for l, c in _TYPE_COLOURS.items()]
        ax.legend(handles=legend_handles, loc="lower left", fontsize=8, framealpha=0.8)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
