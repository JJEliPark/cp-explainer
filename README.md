# CP-Explainer: A Visualization Tool for Core-Periphery Analysis

<p align="center">
  <img src="./graph.png" alt="CP-Explainer Visualization Example" width="90%"/>
  <br/>
  <i>Figure 1: Example of CP-Explainer Visualization</i>
</p>

**CP-Explainer** is a web-based interactive system designed to simplify and enhance the analysis of core-periphery (CP) structures in networks. It provides an integrated analytical environment with intuitive visualizations, detailed algorithm explanations, and no-code interaction, making CP analysis accessible for users of all expertise levels.

🎥 [Watch the Demo Video](https://youtu.be/GAMnm-1YHw8)  
🚀 [Access the Live Demo](https://cp-explainer.cloud.run/)

---

## Features

### Key Features

#### 1. **Network Visualization with Multiple Data Formats**
- Supports NetworkX 3.x compatible formats: `.gexf`, `.gephi`, `.gml`, `.graphml`, `.adjlist`, `.edgelist`, `.net`, `.graph6`, `.sparse6`, `.json`, `.xlsx`, and `.csv` (`.yaml` and `.gpickle` are excluded as they were removed in NetworkX 3.x).
- Includes built-in **one-click sample datasets** directly on the home screen (`Load Sample Data`):
  - `LesMiserables.gexf` (Les Misérables)
  - `barabasi_albert_graph.gexf` (Barabási–Albert Graph)
  - `starwars-networkx-formatted.json` (Star Wars Network)
  - `airlines.graphml` (Airlines Network)

#### 2. **Application of Core-Periphery Algorithms**
- Borgatti–Everett, Brusco, Lip, Holme, Silva, LowRankCore, Rossa, Minre, and Rombach.

#### 3. **Detailed Panels for Comprehensive Analysis**
- Graph statistics overview, node details, connected neighbors, connection probability, adjacency matrix heatmap, and closeness centrality boxplot.

#### 4. **User-Friendly Features**
- Per-session isolation via `X-Session-Id` header so multiple users can analyze graphs concurrently without overwriting each other's state.
- Export analyzed graph data and adjust thresholds interactively.

---

## Requirements

- **Python 3.11+**
- **Node.js 20+** (React with TypeScript)
- *(Optional)* Conda or Docker

---

## Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/JJEliPark/cp-explainer.git
   cd cp-explainer
   ```

2. **Set up Python Environment**
   ```bash
   conda create -n cp-explainer python=3.11
   conda activate cp-explainer
   pip install -r requirements.txt
   ```

3. **Install React TypeScript Dependencies**
   ```bash
   cd cp-exp
   npm install
   cd ..
   ```

---

## Usage

### Local Development
1. **Start the FastAPI Backend (port 8000)**
   ```bash
   cd app
   uvicorn main:app --reload
   ```
2. **Start the React Frontend (port 3000)**
   ```bash
   cd cp-exp
   npm start
   ```
   > API requests automatically proxy to `http://localhost:8000` in local development via `"proxy"` in `cp-exp/package.json`. To target a different backend URL, set `REACT_APP_API_URL` before running `npm start` or `npm run build`.

### Docker (Single-Container Production Build)
The provided `Dockerfile` builds the React frontend and serves both the static assets and FastAPI backend from a single container on port `8080` (compatible with Google Cloud Run):
```bash
docker build -t cp-explainer .
docker run -p 8080:8080 cp-explainer
```

---

## Feedback and Contributions

We welcome feedback and suggestions for improving CP-Explainer. Feel free to open issues or contribute enhancements through pull requests.

---

## License

This project is licensed under the terms of the Creative Commons Attribution License.
