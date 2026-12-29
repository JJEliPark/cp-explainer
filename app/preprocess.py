import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go


SUPPORTED_EXTENSIONS = (
    ".gexf",
    ".gephi",
    ".gml",
    ".graphml",
    ".adjlist",
    ".edgelist",
    ".net",
    ".graph6",
    ".sparse6",
    ".json",
    ".xlsx",
    ".csv",
)


def _to_json_safe(value: Any) -> Any:
    """Convert numpy/scalar values inside attribute dicts into JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _to_simple_undirected(G: nx.Graph) -> nx.Graph:
    """Normalize MultiGraph/DiGraph into a simple undirected Graph without self-loops."""
    if isinstance(G, (nx.MultiGraph, nx.MultiDiGraph)):
        G = nx.Graph(G)
    if G.is_directed():
        G = G.to_undirected()
    return G


def load_excel_to_graph(excel_file_path: str) -> nx.Graph:
    df = pd.read_excel(excel_file_path)
    if "weight" in df.columns:
        return nx.from_pandas_edgelist(df, source="source", target="target", edge_attr="weight")
    return nx.from_pandas_edgelist(df, source="source", target="target")


def load_csv_to_graph(csv_file_path: str) -> nx.Graph:
    df = pd.read_csv(csv_file_path)
    if "weight" in df.columns:
        return nx.from_pandas_edgelist(df, source="source", target="target", edge_attr="weight")
    return nx.from_pandas_edgelist(df, source="source", target="target")


def load_gml_to_graph(gml_file_path: str) -> nx.Graph:
    return nx.read_gml(gml_file_path)


def load_gexf_to_graph(gexf_file_path: str) -> nx.Graph:
    return nx.read_gexf(gexf_file_path)


def load_graphml_to_graph(graphml_file_path: str) -> nx.Graph:
    return nx.read_graphml(graphml_file_path)


def load_adjlist_to_graph(adjlist_file_path: str) -> nx.Graph:
    return nx.read_adjlist(adjlist_file_path)


def load_edgelist_to_graph(edgelist_file_path: str) -> nx.Graph:
    return nx.read_edgelist(edgelist_file_path)


def load_pajek_to_graph(pajek_file_path: str) -> nx.Graph:
    return nx.read_pajek(pajek_file_path)


def load_graph6_to_graph(graph6_file_path: str) -> nx.Graph:
    return nx.read_graph6(graph6_file_path)


def load_sparse6_to_graph(sparse6_file_path: str) -> nx.Graph:
    return nx.read_sparse6(sparse6_file_path)


def load_multiline_adjlist_to_graph(multiline_adjlist_file_path: str) -> nx.Graph:
    return nx.read_multiline_adjlist(multiline_adjlist_file_path)


def load_json_to_graph(json_file_path: str) -> nx.Graph:
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data)


def load_graph(file_path: str) -> nx.Graph:
    """Unified graph loader supporting all NetworkX 3.x compatible formats."""
    ext = Path(file_path).suffix.lower()
    loaders = {
        ".gexf": load_gexf_to_graph,
        ".gephi": load_gexf_to_graph,
        ".gml": load_gml_to_graph,
        ".graphml": load_graphml_to_graph,
        ".adjlist": load_adjlist_to_graph,
        ".edgelist": load_edgelist_to_graph,
        ".net": load_pajek_to_graph,
        ".graph6": load_graph6_to_graph,
        ".sparse6": load_sparse6_to_graph,
        ".json": load_json_to_graph,
        ".xlsx": load_excel_to_graph,
        ".csv": load_csv_to_graph,
    }
    loader = loaders.get(ext)
    if loader is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file format '{ext}'. Supported formats: {supported}")
    return loader(str(file_path))


def _summary_stats(values_dict: Optional[Dict[Any, float]]) -> tuple[Optional[float], Optional[float]]:
    if not values_dict:
        return None, None
    vals = [float(v) for v in values_dict.values() if v is not None]
    if not vals:
        return None, None
    return max(vals), sum(vals) / len(vals)


def compute_graph_bundle(G: nx.Graph) -> Dict[str, Any]:
    """Compute normalized graph, overview metrics, centralities, and layout ONCE."""
    G = _to_simple_undirected(G)
    G.remove_edges_from(nx.selfloop_edges(G))

    node_count = G.number_of_nodes()
    edge_count = G.number_of_edges()
    degree = dict(G.degree())
    avg_degree = (sum(degree.values()) / float(node_count)) if node_count > 0 else 0.0
    density = nx.density(G) if node_count > 1 else 0.0

    try:
        avg_clustering = nx.average_clustering(G) if node_count > 0 else 0.0
    except Exception:
        avg_clustering = None

    try:
        avg_shortest_path = nx.average_shortest_path_length(G) if (node_count > 1 and nx.is_connected(G)) else None
    except Exception:
        avg_shortest_path = None

    try:
        degree_centrality = nx.degree_centrality(G) if node_count > 0 else {}
    except Exception:
        degree_centrality = None

    try:
        betweenness_centrality = nx.betweenness_centrality(G, weight="weight") if node_count > 0 else {}
    except Exception:
        betweenness_centrality = None

    try:
        closeness_centrality = nx.closeness_centrality(G) if node_count > 0 else {}
    except Exception:
        closeness_centrality = None

    try:
        eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-4) if node_count > 0 else {}
    except Exception:
        eigenvector_centrality = None

    deg_max, deg_avg = _summary_stats(degree_centrality)
    bet_max, bet_avg = _summary_stats(betweenness_centrality)
    clo_max, clo_avg = _summary_stats(closeness_centrality)
    eig_max, eig_avg = _summary_stats(eigenvector_centrality)

    overview = {
        "node_count": node_count,
        "edge_count": edge_count,
        "average_degree": avg_degree,
        "density": density,
        "average_clustering_coefficient": avg_clustering,
        "average_shortest_path_length": avg_shortest_path,
        "degree_centrality_max": deg_max,
        "degree_centrality_avg": deg_avg,
        "betweenness_centrality_max": bet_max,
        "betweenness_centrality_avg": bet_avg,
        "closeness_centrality_max": clo_max,
        "closeness_centrality_avg": clo_avg,
        "eigenvector_centrality_max": eig_max,
        "eigenvector_centrality_avg": eig_avg,
    }

    pos = nx.spring_layout(G) if node_count > 0 else {}

    def _safe_float(d: Optional[Dict[Any, float]], key: Any) -> float:
        if not d:
            return 0.0
        val = d.get(key)
        return float(val) if val is not None else 0.0

    nodes: List[Dict[str, Any]] = []
    for n, data in G.nodes(data=True):
        node_id = str(n)
        label = str(data.get("label", node_id))
        xy = pos.get(n, (0.0, 0.0))
        nodes.append(
            {
                "id": node_id,
                "key": node_id,
                "label": label,
                "x": float(xy[0]),
                "y": float(xy[1]),
                "degree": int(degree.get(n, 0)),
                "degree_centrality": _safe_float(degree_centrality, n),
                "betweenness_centrality": _safe_float(betweenness_centrality, n),
                "closeness_centrality": _safe_float(closeness_centrality, n),
                "eigenvector_centrality": _safe_float(eigenvector_centrality, n),
                "core_periphery": 0.0,
                "core_periphery_score": 0.0,
                "group": 0,
                "attributes": _to_json_safe(data),
            }
        )

    edges: List[Dict[str, Any]] = []
    for u, v, data in G.edges(data=True):
        raw_weight = data.get("weight", 1.0)
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            weight = 1.0
        edges.append(
            {
                "source": str(u),
                "target": str(v),
                "weight": weight,
                "attributes": _to_json_safe(data),
            }
        )

    base_node_edge = {"nodes": nodes, "edges": edges}
    return {
        "graph": G,
        "overview": overview,
        "base_node_edge": base_node_edge,
    }


def apply_cp_to_node_edge(
    base_node_edge: Dict[str, Any],
    cp_index: Optional[Any] = None,
    cp_cluster: Optional[Any] = None,
    cp_node_metric: Optional[Any] = None,
) -> Dict[str, Any]:
    """Attach CP scores/clusters to a cached base_node_edge payload in O(N)."""
    updated_nodes = []
    for idx, node in enumerate(base_node_edge["nodes"]):
        node_copy = dict(node)
        node_copy["core_periphery"] = float(cp_index[idx]) if cp_index is not None else 0.0
        node_copy["core_periphery_score"] = float(cp_node_metric[idx]) if cp_node_metric is not None else 0.0
        node_copy["group"] = int(cp_cluster[idx]) if cp_cluster is not None else 0
        updated_nodes.append(node_copy)
    return {
        "nodes": updated_nodes,
        "edges": base_node_edge["edges"],
    }


def graph_overview(G: nx.Graph) -> Dict[str, Any]:
    return compute_graph_bundle(G)["overview"]


def graph_node_edge(
    G: nx.Graph,
    cp_index: Optional[Any] = None,
    cp_cluster: Optional[Any] = None,
    cp_node_metric: Optional[Any] = None,
) -> Dict[str, Any]:
    base = compute_graph_bundle(G)["base_node_edge"]
    return apply_cp_to_node_edge(base, cp_index=cp_index, cp_cluster=cp_cluster, cp_node_metric=cp_node_metric)


def graph_adjacency(G: nx.Graph, cp_index: Any, threshold: float = 0.5) -> str:
    nodes_list = list(G.nodes())
    if not nodes_list:
        fig = go.Figure()
        fig.update_layout(width=300, height=300, margin=dict(l=0, r=0, t=30, b=30))
        return fig.to_json()

    node_degrees = dict(G.degree())
    core_nodes = [i for i, x in enumerate(cp_index) if x >= threshold]
    periphery_nodes = [i for i, x in enumerate(cp_index) if x < threshold]

    core_nodes_sorted = sorted(core_nodes, key=lambda idx: node_degrees[nodes_list[idx]], reverse=True)
    periphery_nodes_sorted = sorted(periphery_nodes, key=lambda idx: node_degrees[nodes_list[idx]], reverse=True)
    new_order = core_nodes_sorted + periphery_nodes_sorted

    A = nx.to_numpy_array(G, nodelist=nodes_list)
    adjacency_matrix = A[new_order, :][:, new_order]

    node_labels = [str(G.nodes[nodes_list[idx]].get("label", f"Node {idx}")) for idx in new_order]

    colorscale = [
        [0, "#FFFFFF"],
        [1, "#87CEEB"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=adjacency_matrix,
            zmin=0,
            zmax=1,
            x=node_labels,
            y=node_labels,
            colorscale=colorscale,
            showscale=False,
        )
    )

    boundary_index = len(core_nodes_sorted)
    fig.add_shape(
        type="line",
        x0=boundary_index - 0.5,
        y0=-0.5,
        x1=boundary_index - 0.5,
        y1=len(new_order) - 0.5,
        line=dict(color="black", width=1),
    )
    fig.add_shape(
        type="line",
        x0=-0.5,
        y0=boundary_index - 0.5,
        x1=len(new_order) - 0.5,
        y1=boundary_index - 0.5,
        line=dict(color="black", width=1),
    )

    fig.update_layout(
        autosize=False,
        width=300,
        height=300,
        margin=dict(l=0, r=0, t=30, b=30),
        xaxis=dict(
            showticklabels=False,
            mirror=True,
            linecolor="black",
            linewidth=1,
            showgrid=False,
            constrain="domain",
        ),
        yaxis=dict(
            showticklabels=False,
            mirror=True,
            linecolor="black",
            linewidth=1,
            showgrid=False,
            autorange="reversed",
            scaleanchor="x",
            constrain="domain",
        ),
    )

    return fig.to_json()


def create_core_periphery_boxplots(core_nodes: List[Dict[str, Any]], periphery_nodes: List[Dict[str, Any]]) -> str:
    core_closeness = [node["closeness_centrality"] for node in core_nodes if node.get("closeness_centrality") is not None]
    periphery_closeness = [node["closeness_centrality"] for node in periphery_nodes if node.get("closeness_centrality") is not None]

    all_closeness = core_closeness + periphery_closeness
    overall_avg = sum(all_closeness) / len(all_closeness) if all_closeness else 0.0

    fig = go.Figure()
    fig.add_trace(
        go.Box(
            y=core_closeness,
            name="Core",
            marker_color="#87CEEB",
        )
    )
    fig.add_trace(
        go.Box(
            y=periphery_closeness,
            name="Periphery",
            marker=dict(
                color="#CFD4DA",
                line=dict(color="#CFD4DA"),
            ),
            fillcolor="#FFFFFF",
        )
    )
    fig.add_shape(
        type="line",
        x0=-0.5,
        x1=1.5,
        y0=overall_avg,
        y1=overall_avg,
        line=dict(
            color="#CFD4DA",
            width=2,
            dash="dash",
        ),
    )
    fig.update_layout(
        showlegend=False,
        width=300,
        height=300,
        margin=dict(l=0, r=0, t=30, b=30),
    )
    return fig.to_json()
