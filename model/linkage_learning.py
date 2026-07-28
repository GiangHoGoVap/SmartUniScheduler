import numpy as np
import networkx as nx
import plotly.graph_objects as go
import csv
import matplotlib.pyplot as plt

class LinkageGraph:
    def __init__(self, class_ids):
        self.class_ids = list(class_ids)
        self.class_count = len(class_ids)
        self.weights = np.zeros((self.class_count, self.class_count))
        self.support = np.zeros((self.class_count, self.class_count), dtype=int)
        self._id_to_idx = {cid: i for i, cid in enumerate(self.class_ids)}

    def apply_decay(self, decay):
        if decay < 1.0:
            self.weights *= decay

    def update_from_probe(self, i, j, df):
        if df <= 0.0:
            return
        self.weights[i, j] += df
        self.weights[j, i] += df
        self.support[i, j] += 1
        self.support[j, i] += 1

    def community_blocks(self, min_weight=0.0, top_k=None, min_support=1):
        mask = np.triu((self.weights > min_weight) & (self.support >= min_support), k=1)
        ii, jj = np.where(mask)
        if len(ii) == 0:
            return [[i] for i in range(self.class_count)]
        weights = self.weights[ii, jj]
        order   = np.argsort(weights)[::-1]
        if top_k is not None:
            order = order[:top_k]
        G = nx.Graph()
        G.add_nodes_from(range(self.class_count))
        for o in order:
            G.add_edge(int(ii[o]), int(jj[o]), weight=float(weights[o]))
        communities = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
        return [sorted(list(c)) for c in communities]
    
    def debug(self):
        total_edges = np.sum(self.weights > 0) // 2
        total_probes = np.sum(self.support) // 2
        print(f"Total edges with weight > 0 : {total_edges}")
        print(f"Total probe interactions    : {total_probes}")
        print(f"Max weight                  : {self.weights.max():.6f}")
        print(f"Max support                 : {self.support.max()}")

    def get_top_edges(self, min_weight=0.0, top_k=None, min_support=1):
        mask = np.triu((self.weights > min_weight) & (self.support >= min_support), k=1)
        ii, jj = np.where(mask)
        if len(ii) == 0:
            return []

        weights = self.weights[ii, jj]
        supports = self.support[ii, jj]
        order = np.argsort(weights)[::-1]
        if top_k is not None:
            order = order[:top_k]

        rows = []
        for o in order:
            i = int(ii[o])
            j = int(jj[o])
            rows.append({ "courseA": self.class_ids[i], "courseB": self.class_ids[j], "weight": float(weights[o]), "support": int(supports[o]) })
        return rows

    def save_top_edges_csv(self, path, min_weight=0.0, top_k=None, min_support=1):
        rows = self.get_top_edges(min_weight=min_weight, top_k=top_k, min_support=min_support)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["courseA", "courseB", "weight", "support"])
            for r in rows:
                writer.writerow([r["courseA"], r["courseB"], f"{r['weight']:.6f}", r["support"]])
        print(f"Top linkage edges saved to {path}")

    def print_top_edges(self, title=None, min_weight=0.0, top_k=15, min_support=1):
        rows = self.get_top_edges(min_weight=min_weight, top_k=top_k, min_support=min_support)
        if title:
            print(title)
        if not rows:
            print("No linkage edges matched the filters.")
            return

        print(f"{'courseA':<18} {'courseB':<18} {'weight':>10} {'support':>8}")
        print("-" * 60)
        for r in rows:
            print(f"{r['courseA']:<18} {r['courseB']:<18} {r['weight']:>10.6f} {r['support']:>8}")
    
    def plot_3d_interactive(self, path, min_weight=0.0, top_k=None, min_support=1, highlight_nodes=None):
        mask = np.triu((self.weights > min_weight) & (self.support >= min_support), k=1)
        ii, jj = np.where(mask)
        if len(ii) == 0:
            print("No edges to plot.")
            return

        weights = self.weights[ii, jj]
        order = np.argsort(weights)[::-1]
        if top_k is not None:
            order = order[:top_k]

        G = nx.Graph()
        G.add_nodes_from(range(self.class_count))
        for o in order:
            G.add_edge(int(ii[o]), int(jj[o]), weight=float(weights[o]))

        labels = {i: self.class_ids[i] for i in G.nodes()}
        pos = nx.spring_layout(G, dim=3, k=0.6, seed=42)

        edge_x, edge_y, edge_z = [], [], []
        for u, v in G.edges():
            edge_x += [pos[u][0], pos[v][0], None]
            edge_y += [pos[u][1], pos[v][1], None]
            edge_z += [pos[u][2], pos[v][2], None]

        hl = highlight_nodes or set()
        node_labels = [labels[n] for n in G.nodes()]
        node_colors = ["#E45756" if labels[n] in hl else "#4C78A8" for n in G.nodes()]
        node_sizes = [6 + 4 * G.degree(n) for n in G.nodes()]  

        fig = go.Figure()
        fig.add_trace(go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode="lines", line=dict(color="#F58518", width=2), hoverinfo="none"))
        fig.add_trace(go.Scatter3d(x=[pos[n][0] for n in G.nodes()], y=[pos[n][1] for n in G.nodes()], z=[pos[n][2] for n in G.nodes()], mode="markers+text", text=node_labels, textposition="top center", hovertext=[f"{labels[n]}<br>degree: {G.degree(n)}<br>max_w: {max((G[n][nb]['weight'] for nb in G.neighbors(n)), default=0):.3f}" for n in G.nodes()], hoverinfo="text", marker=dict(size=node_sizes, color=node_colors, opacity=0.9)))
        fig.update_layout(showlegend=False, margin=dict(l=0, r=0, t=0, b=0), scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)))
        fig.write_html(path, include_plotlyjs="cdn")
        print(f"Graph saved to {path}")

    def plot_2d_paper(
        self,
        path,
        min_weight=0.0,
        top_k=50,
        min_support=2,
        label_top_hubs=12,
        seed=42,
        figsize=(10, 8),
        dpi=300,
    ):
        """
        Publication-style linkage graph:
        - top-K edges only
        - largest connected component only
        - community-colored nodes
        - edge thickness proportional to weight
        - node size proportional to degree
        - labels only for top hubs
        - 2D spring layout
        """
        rows = self.get_top_edges(min_weight=min_weight, top_k=top_k, min_support=min_support)
        if not rows:
            print("No edges to plot.")
            return

        G = nx.Graph()
        for r in rows:
            i = self._id_to_idx[r["courseA"]]
            j = self._id_to_idx[r["courseB"]]
            G.add_edge(i, j, weight=float(r["weight"]), support=int(r["support"]))

        if G.number_of_edges() == 0:
            print("No edges in graph after filtering.")
            return

        # Keep only the largest connected component for paper readability.
        largest_nodes = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_nodes).copy()

        communities = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
        community_of = {}
        for cid, comm in enumerate(communities):
            for n in comm:
                community_of[n] = cid

        pos = nx.spring_layout(G, seed=seed, weight="weight", dim=2)

        edges = list(G.edges(data=True))
        edge_weights = np.array([d["weight"] for _, _, d in edges], dtype=float)
        w_min = float(edge_weights.min())
        w_max = float(edge_weights.max())
        if w_max > w_min:
            edge_widths = 1.0 + 5.0 * (edge_weights - w_min) / (w_max - w_min)
        else:
            edge_widths = np.full_like(edge_weights, 2.5)

        degrees = dict(G.degree())
        deg_vals = np.array([degrees[n] for n in G.nodes()], dtype=float)
        d_min = float(deg_vals.min())
        d_max = float(deg_vals.max())
        if d_max > d_min:
            node_sizes = 180.0 + 820.0 * (deg_vals - d_min) / (d_max - d_min)
        else:
            node_sizes = np.full_like(deg_vals, 360.0)

        color_values = np.array([community_of[n] for n in G.nodes()], dtype=float)

        fig, ax = plt.subplots(figsize=figsize)
        nx.draw_networkx_edges(
            G,
            pos,
            ax=ax,
            width=edge_widths,
            edge_color="#6e6e6e",
            alpha=0.45,
        )
        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_size=node_sizes,
            node_color=color_values,
            cmap=plt.cm.tab20,
            linewidths=0.6,
            edgecolors="white",
            alpha=0.95,
        )

        top_hubs = sorted(degrees.items(), key=lambda t: t[1], reverse=True)[:label_top_hubs]
        label_map = {node: self.class_ids[node] for node, _ in top_hubs}
        nx.draw_networkx_labels(
            G,
            pos,
            labels=label_map,
            ax=ax,
            font_size=8,
            font_weight="bold",
        )

        ax.set_axis_off()
        ax.set_title(
            f"Linkage Graph (Top {top_k} edges, LCC, communities)",
            fontsize=12,
            pad=10,
        )
        fig.tight_layout()
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"2D paper graph saved to {path}")

_graph_registry: dict = {}
_community_cache: dict = {}

def register_graph(key: str, graph: LinkageGraph):
    _graph_registry[key] = graph

def get_graph(key: str) -> LinkageGraph:
    return _graph_registry[key]

def update_community_cache(key: str, min_weight: float = 0.0, min_support: int = 2):
    graph = _graph_registry[key]
    blocks = graph.community_blocks(min_weight=min_weight, min_support=min_support)
    _community_cache[key] = blocks

def get_community_cache(key: str):
    return _community_cache.get(key, [])