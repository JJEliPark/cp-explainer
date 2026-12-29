from collections import OrderedDict
import json
import re
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import preprocess
from algorithms.borgatti_everett import Borgatti_Everett
from algorithms.brusco import Brusco
from algorithms.holme import Holme
from algorithms.lip import Lip
from algorithms.low_rank_core import Low_Rank_Core
from algorithms.minre import Minre
from algorithms.rombach import Rombach
from algorithms.rossa import Rossa
from algorithms.silva import Silva


app = FastAPI()

# CORS configuration (same-origin when served via FastAPI; allow localhost:3000 for local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploaded_files"
SAMPLE_DIR = APP_DIR / "sample_data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

MAX_SESSIONS = 50
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_sessions_lock = threading.Lock()
_sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

SAMPLE_LABELS: Dict[str, str] = {
    "LesMiserables.gexf": "Les Misérables (GEXF)",
    "barabasi_albert_graph.gexf": "Barabási–Albert Graph (GEXF)",
    "starwars-networkx-formatted.json": "Star Wars Network (JSON)",
    "airlines.graphml": "Airlines Network (GraphML)",
}

NO_CACHE_HEADERS = {
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "Pragma": "no-cache",
    "Expires": "0",
}


class NodeData(BaseModel):
    id: str
    key: str
    label: str
    x: float
    y: float
    degree: int
    degree_centrality: Optional[float] = 0.0
    betweenness_centrality: Optional[float] = 0.0
    closeness_centrality: Optional[float] = 0.0
    eigenvector_centrality: Optional[float] = 0.0
    core_periphery: Optional[float] = 0.0
    core_periphery_score: Optional[float] = 0.0
    group: Optional[int] = 0
    attributes: Dict[str, Any] = {}


class EdgeData(BaseModel):
    source: str
    target: str
    weight: float = 1.0
    attributes: Dict[str, Any] = {}


class GraphData(BaseModel):
    nodes: List[NodeData]
    edges: List[EdgeData]
    core_indices: List[int]


class GraphWithMethod(BaseModel):
    graphData: GraphData
    method: str


class SampleRequest(BaseModel):
    filename: str


def _safe_filename(filename: str) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required.")
    if "/" in filename or "\\" in filename or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    safe = Path(filename).name
    if safe in ("", ".", "..") or safe != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return safe


def _get_session_id(request: Request) -> str:
    raw = request.headers.get("X-Session-Id") or request.query_params.get("session_id") or "default"
    if _SESSION_ID_RE.match(raw):
        return raw
    return "default"


def _get_session(session_id: str) -> Dict[str, Any]:
    with _sessions_lock:
        session = _sessions.get(session_id)
        if session is None:
            session = {
                "filename": None,
                "graph": None,
                "overview": None,
                "base_node_edge": None,
                "node_edge": None,
                "metric": None,
                "parameters": {},
            }
            _sessions[session_id] = session
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)
        else:
            _sessions.move_to_end(session_id)
        return session


def _resolve_graph_file(session_id: str, filename: str) -> Path:
    safe_name = _safe_filename(filename)
    user_file = UPLOAD_DIR / session_id / safe_name
    if user_file.exists():
        return user_file
    sample_file = SAMPLE_DIR / safe_name
    if sample_file.exists():
        return sample_file
    raise HTTPException(status_code=404, detail="File not found")


def _ensure_graph_loaded(session_id: str, filename: str, force_reload: bool = False) -> Dict[str, Any]:
    safe_name = _safe_filename(filename)
    session = _get_session(session_id)
    if (
        not force_reload
        and session["filename"] == safe_name
        and session["graph"] is not None
        and session["overview"] is not None
        and session["base_node_edge"] is not None
    ):
        return session

    file_location = _resolve_graph_file(session_id, safe_name)
    try:
        raw_graph = preprocess.load_graph(str(file_location))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load graph: {e}")

    bundle = preprocess.compute_graph_bundle(raw_graph)
    session["filename"] = safe_name
    session["graph"] = bundle["graph"]
    session["overview"] = bundle["overview"]
    session["base_node_edge"] = bundle["base_node_edge"]
    session["node_edge"] = bundle["base_node_edge"]
    session["metric"] = None
    return session


def _build_nx_graph_from_payload(graph_data: Dict[str, Any], include_cp_score: bool = False) -> tuple[nx.Graph, List[float]]:
    G = nx.Graph()
    core_index: List[float] = []
    for node in graph_data["nodes"]:
        attrs: Dict[str, Any] = {
            "label": node["label"],
            "degree": node["degree"],
            "degree_centrality": node.get("degree_centrality", 0.0),
            "betweenness_centrality": node.get("betweenness_centrality", 0.0),
            "closeness_centrality": node.get("closeness_centrality", 0.0),
            "eigenvector_centrality": node.get("eigenvector_centrality", 0.0),
            "core_periphery": node.get("core_periphery", 0.0),
            "attributes": node.get("attributes", {}),
            "pos": (node["x"], node["y"]),
        }
        if include_cp_score:
            attrs["core_periphery_score"] = node.get("core_periphery_score", 0.0)
        G.add_node(node["id"], **attrs)
        core_index.append(float(node.get("core_periphery", 0.0)))

    for edge in graph_data["edges"]:
        G.add_edge(
            edge["source"],
            edge["target"],
            weight=edge.get("weight", 1.0),
            attributes=edge.get("attributes", {}),
        )
    return G, core_index


@app.get("/samples/")
def list_samples():
    files = sorted(
        f.name for f in SAMPLE_DIR.iterdir() if f.is_file() and not f.name.startswith("._")
    )
    return {
        "samples": [
            {"filename": name, "label": SAMPLE_LABELS.get(name, name)}
            for name in files
        ]
    }


@app.post("/load-sample/")
def load_sample_data(payload: SampleRequest, request: Request):
    session_id = _get_session_id(request)
    safe_name = _safe_filename(payload.filename)
    sample_file = SAMPLE_DIR / safe_name
    if not sample_file.exists():
        raise HTTPException(status_code=404, detail="Sample file not found")

    _ensure_graph_loaded(session_id, safe_name, force_reload=True)
    return JSONResponse(
        content={"message": "Sample loaded successfully", "filename": safe_name}
    )


@app.post("/uploadfile/")
async def upload_file(file: UploadFile, request: Request):
    try:
        session_id = _get_session_id(request)
        safe_name = _safe_filename(file.filename or "")
        session_upload_dir = UPLOAD_DIR / session_id
        session_upload_dir.mkdir(parents=True, exist_ok=True)
        save_to = session_upload_dir / safe_name

        data = await file.read()
        with open(save_to, "wb") as f:
            f.write(data)

        return JSONResponse(content={"message": "File uploaded successfully", "filename": safe_name})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/overview/")
def get_graph_overview(filename: str, request: Request):
    session_id = _get_session_id(request)
    session = _ensure_graph_loaded(session_id, filename)
    return JSONResponse(
        content={
            "message": "Graph overview computed successfully",
            "filepath": "overview.json",
            "overview": session["overview"],
        }
    )


@app.get("/graph/overview-json/")
def get_graph_overview_json(request: Request):
    session = _get_session(_get_session_id(request))
    if session["overview"] is None:
        raise HTTPException(status_code=404, detail="Overview data not found")
    return JSONResponse(content=session["overview"], headers=NO_CACHE_HEADERS)


@app.get("/graph/metric-file/")
def get_graph_metric_file(request: Request):
    session = _get_session(_get_session_id(request))
    if session["metric"] is None:
        raise HTTPException(status_code=404, detail="Metric data not found")
    return JSONResponse(content=session["metric"], headers=NO_CACHE_HEADERS)


@app.get("/graph/node-edge/")
def get_graph_node_edge(filename: str, request: Request):
    session_id = _get_session_id(request)
    _ensure_graph_loaded(session_id, filename)
    return JSONResponse(
        content={"message": "Node edge data ready", "filepath": "node_edge.json"}
    )


@app.get("/graph/node-edge-json/")
def get_graph_node_edge_json(request: Request):
    session = _get_session(_get_session_id(request))
    if session["node_edge"] is None:
        raise HTTPException(status_code=404, detail="Node Edge data not found")
    return JSONResponse(content=session["node_edge"], headers=NO_CACHE_HEADERS)


@app.get("/graph/adjacency-init/")
def get_graph_adjacency_json(filename: str, request: Request):
    try:
        session_id = _get_session_id(request)
        session = _ensure_graph_loaded(session_id, filename)
        graph = session["graph"]
        cp_index = np.zeros(graph.number_of_nodes())
        graph_json = preprocess.graph_adjacency(G=graph, cp_index=cp_index)
        return JSONResponse(content=graph_json)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/graph/adjacency-update/")
def get_graph_adjacency_update(request_body: dict):
    try:
        graph_data = request_body.get("graphData")
        threshold = request_body.get("threshold")
        if not graph_data or threshold is None:
            raise ValueError("Invalid input data")

        G, core_index = _build_nx_graph_from_payload(graph_data)
        graph_json = preprocess.graph_adjacency(G=G, cp_index=core_index, threshold=float(threshold))
        return JSONResponse(content=graph_json)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/graph/centrality_box/")
def get_centrality_box(request_body: dict):
    try:
        graph_data = request_body.get("graphData")
        threshold = request_body.get("threshold")
        if not graph_data or threshold is None:
            raise ValueError("Invalid input data")

        thr = float(threshold)
        core_nodes = [n for n in graph_data["nodes"] if float(n.get("core_periphery", 0.0)) >= thr]
        periphery_nodes = [n for n in graph_data["nodes"] if float(n.get("core_periphery", 0.0)) < thr]

        graph_json = preprocess.create_core_periphery_boxplots(core_nodes, periphery_nodes)
        return JSONResponse(content=graph_json)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/algorithm")
def apply_algorithm(
    filename: str,
    method: str,
    request: Request,
    parameters: Optional[str] = None,
):
    try:
        session_id = _get_session_id(request)
        safe_name = _safe_filename(filename)
        session = _ensure_graph_loaded(session_id, safe_name)

        parameters_dict = json.loads(parameters) if parameters else {}
        session["parameters"][safe_name] = parameters_dict

        graph = session["graph"]
        base_node_edge = session["base_node_edge"]
        A = nx.to_numpy_array(graph)
        n = A.shape[0]

        if method == "BE":
            model = Borgatti_Everett(graph, A, n)
            n_iterations = int(parameters_dict.get("n_iter") or 1000)
            cp_index, cp_metric, _ = model.fit(n_iterations)
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=cp_index)
            metric = {"rho": float(cp_metric)}

        elif method == "Brusco":
            model = Brusco(graph, A, n)
            n_iterations = int(parameters_dict.get("n_iter") or 1000)
            cp_index, cp_metric, _ = model.fit(n_iterations)
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=cp_index)
            metric = {"Z": int(cp_metric)}

        elif method == "Holme":
            model = Holme(graph)
            n_iterations = int(parameters_dict.get("n_iter") or 100)
            cp_metric, core_indices, core_centrality = model.holme_metric(graph, n_iterations)
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=core_indices)
            metric = {"C_cp": float(cp_metric), "Core_Centrality": float(core_centrality)}

        elif method == "Lip":
            model = Lip(graph, A)
            z_influence, core_indices, z = model.calculate()
            node_edge_data = preprocess.apply_cp_to_node_edge(
                base_node_edge, cp_index=core_indices, cp_node_metric=z_influence
            )
            metric = {"Z": int(z)}

        elif method == "LLC":
            model = Low_Rank_Core(graph)
            beta_raw = parameters_dict.get("beta")
            beta = float(beta_raw) if beta_raw not in (None, "") else None
            scores, core_indices, q = model.low_rank_core(beta=beta)
            node_edge_data = preprocess.apply_cp_to_node_edge(
                base_node_edge, cp_index=core_indices, cp_node_metric=scores
            )
            metric = {"Q": float(q)}

        elif method == "Minre":
            model = Minre(graph, A)
            n_iterations = int(parameters_dict.get("n_iter") or 10000)
            w, _, PRE = model.minres(max_iter=n_iterations)
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=w, cp_node_metric=w)
            metric = {"PRE": float(PRE)}

        elif method == "Rombach":
            model = Rombach(graph, A)
            n_iterations = int(parameters_dict.get("n_iter") or 10000)
            _, core_scores_optimized, _, R_gamma = model.optimize(step=n_iterations)
            node_edge_data = preprocess.apply_cp_to_node_edge(
                base_node_edge, cp_index=core_scores_optimized, cp_node_metric=core_scores_optimized
            )
            metric = {"R_gamma": float(R_gamma)}

        elif method == "Silva":
            model = Silva(graph)
            threshold = float(parameters_dict.get("threshold") or 0.9)
            cc, core_indices, _, _ = model.silva_core_coefficient(graph, threshold)
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=core_indices)
            metric = {"cc": float(cc)}

        elif method == "Rossa":
            model = Rossa(graph)
            alpha = model.get_alpha()
            cp_centralization = model.get_cp_centralization()
            node_edge_data = preprocess.apply_cp_to_node_edge(base_node_edge, cp_index=alpha, cp_node_metric=alpha)
            metric = {"cp_centrality": float(cp_centralization)}

        else:
            raise HTTPException(status_code=400, detail=f"Invalid method: {method}")

        session["node_edge"] = node_edge_data
        session["metric"] = metric
        return {"message": "Algorithm applied successfully", "filepath": "node_edge.json", "metric": metric}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/uploadCurrent/")
def upload_graph(data: GraphWithMethod, request: Request):
    try:
        session = _get_session(_get_session_id(request))
        graphData = data.graphData
        method = data.method

        payload_dict = graphData.model_dump()
        G, _ = _build_nx_graph_from_payload(payload_dict, include_cp_score=True)
        core_indices = graphData.core_indices
        A = nx.to_numpy_array(G)
        n = A.shape[0]

        if method == "BE":
            model = Borgatti_Everett(G, A, n)
            rho = model.borgatti_everett_correlation(core_indices)
            metric = {"rho": float(rho)}

        elif method == "Brusco":
            model = Brusco(G, A, n)
            Z = model.brusco_metric(core_indices)
            metric = {"Z": int(Z)}

        elif method == "Holme":
            model = Holme(G)
            nodes = list(G.nodes())
            core_nodes = [nodes[i] for i in core_indices if 0 <= i < len(nodes)]
            c_cp, core_centrality = model.holme_refresh(G, core_nodes)
            metric = {"C_cp": float(c_cp), "Core_Centrality": float(core_centrality)}

        elif method == "Lip":
            model = Lip(G, A)
            z = model.brusco_metric(core_indices)
            metric = {"Z": int(z)}

        elif method == "LLC":
            active_name = session.get("filename")
            params = session["parameters"].get(active_name, {}) if active_name else {}
            beta_raw = params.get("beta")
            beta = float(beta_raw) if beta_raw not in (None, "") else None
            model = Low_Rank_Core(G)
            q = model.low_rank_core_refresh(core_indices, beta=beta)
            metric = {"Q": float(q)}

        elif method == "Minre":
            model = Minre(G, A)
            w = np.array([float(node.core_periphery or 0.0) for node in graphData.nodes], dtype=float)
            metric = {"PRE": float(model.calculate_pre(A, w))}

        elif method == "Rombach":
            model = Rombach(G, A)
            c_vec = np.array([float(node.core_periphery or 0.0) for node in graphData.nodes], dtype=float)
            metric = {"R_gamma": float(model.calculate_core_quality(A, c_vec))}

        elif method == "Silva":
            n_nodes = len(graphData.nodes)
            metric = {"cc": float(len(core_indices) / n_nodes) if n_nodes > 0 else 0.0}

        elif method == "Rossa":
            model = Rossa(G)
            cp_centralization = model.get_cp_centralization()
            metric = {"cp_centrality": float(cp_centralization)}

        else:
            raise HTTPException(status_code=400, detail=f"Invalid method: {method}")

        session["metric"] = metric
        return {"message": "Metric Refreshed.", "metric": metric}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


FRONTEND_BUILD_DIR = APP_DIR.parent / "cp-exp" / "build"
if FRONTEND_BUILD_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_BUILD_DIR), html=True), name="frontend")
