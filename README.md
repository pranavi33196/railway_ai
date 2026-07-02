# Railway Intelligent Recommendation System

An AI-powered railway recommendation platform that uses historical datasets, graph analytics, and machine learning to suggest the best train for a journey — with reliability scoring, delay risk, and explainable recommendations.

This is **not** an IRCTC or RailYatri clone. The focus is intelligent recommendation using data science and graph neural networks, not ticket booking.

## Project Goal

Recommend the best train based on:

- **Reliability Score** — historical performance and route stability
- **Delay Risk** — predicted low / medium / high risk
- **Hidden Better Train** — alternatives with better reliability and minimal extra travel time
- **User Profile** — Student, Family, Business, Senior Citizen, Tourist (weighted preferences)

Every recommendation will include a human-readable explanation (Phase 8).

## Development Roadmap

| Phase | Focus | Status |
|-------|-------|--------|
| 1 | Project setup — structure, config, logging | **Complete** |
| 2 | Data pipeline — load, clean, merge datasets | **Complete** |
| 3 | Graph construction — NetworkX, centrality metrics | **Complete** |
| 4 | Feature engineering — station feature vectors | **Complete** |
| 5 | Machine learning — Random Forest baseline | Planned |
| 6 | Graph neural networks — GCN, GraphSAGE (PyG) | Planned |
| 7 | Recommendation engine — reliability, delay risk, profiles | Planned |
| 8 | Explainable AI — reasons for every recommendation | Planned |
| 9 | Dashboard — Streamlit UI | Planned |
| 10 | Evaluation — model comparison and metrics | Planned |

### Phase Details

1. **Project Setup** — Folder layout, `requirements.txt`, environment and logging configuration, entry point.
2. **Data Pipeline** — JSON/CSV loaders, cleaning, missing values, deduplication, merged dataset export.
3. **Graph Construction** — Stations as nodes, routes as edges, centrality and community detection.
4. **Feature Engineering** — Delay stats, graph metrics, neighbor statistics, normalized feature matrix.
5. **Machine Learning** — Random Forest baseline model trained and persisted.
6. **Graph Neural Networks** — GCN and GraphSAGE with PyTorch Geometric embeddings.
7. **Recommendation Engine** — Multi-signal scoring with user profile weights and top-5 results.
8. **Explainable AI** — Structured explanations for each recommendation.
9. **Dashboard** — Streamlit app for search, results, graph stats, and model comparison.
10. **Evaluation** — Accuracy, precision, recall, F1, ROC-AUC, ranking and recommendation quality.

## Current Status

**Phase 4 is complete.** The feature pipeline builds station feature vectors from delay history, graph metrics, train frequency, and neighbor statistics, then exports raw and normalized matrices to `outputs/features/`.

## Setup

### Prerequisites

- Python 3.10 or newer
- `pip` and a virtual environment (recommended)

### Installation

```bash
cd railway-ai
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

#### PyTorch Geometric (Phase 6+)

`torch-geometric` wheels depend on your PyTorch and CUDA build. After installing PyTorch:

```bash
# CPU example (adjust torch version to match requirements.txt)
pip install torch-geometric -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

For GPU, replace `+cpu` with the CUDA tag from [PyG installation docs](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

Phase 2 requires `pandas`, `numpy`, and `python-dotenv` (see `requirements.txt`).

### Environment Variables

Copy the example file and adjust as needed:

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LOG_TO_FILE` | `true` | Write logs to `outputs/logs/railway_ai.log` |
| `DATA_DIR` | `data` | Raw and processed data path |
| `DATASET_DIR` | `dataset` | Merged dataset output path |
| `OUTPUT_DIR` | `outputs` | General output path |
| `LOG_DIR` | `outputs/logs` | Log file directory |
| `BASE_DIR` | _(auto)_ | Project root override |

## Run

From the project root with your virtual environment activated:

```bash
python main.py
```

Expected behavior:

- Loads settings from `.env` (if present) and environment variables
- Configures console and file logging
- Creates missing output directories
- Logs project paths and phase readiness

### Phase 2 — Data Pipeline

Run the full preprocessing pipeline (load, clean, merge, export):

```bash
python main.py --run-pipeline
```

Or directly:

```bash
python -m preprocessing.pipeline
```

Outputs:

| Path | Description |
|------|-------------|
| `data/processed/*_clean.csv` | Per-source cleaned datasets |
| `dataset/unified_railway_dataset.csv` | Merged unified dataset |
| `dataset/unified_railway_dataset.parquet` | Parquet export (requires `pyarrow`) |
| `outputs/pipeline_report.json` | Row counts, missing-value stats, normalization metadata |

### Phase 3 — Graph Construction

Build the railway network graph from processed route-stop data:

```bash
python main.py --build-graph
```

Or directly:

```bash
python -m graph.pipeline
```

Outputs:

| Path | Description |
|------|-------------|
| `outputs/graph/railway_graph.graphml` | NetworkX graph (stations = nodes, route segments = edges) |
| `outputs/graph/node_metrics.csv` | Degree, betweenness, closeness, PageRank, community ID per station |
| `outputs/graph/edge_list.csv` | Edge attributes: distance, travel time, train frequency |
| `outputs/graph/graph_statistics.json` | Graph summary, centrality stats, community detection metadata |

Edge attributes include **distance (km)**, **travel time (minutes)**, and **train frequency** (number of trains using each segment).

### Phase 4 — Feature Engineering

Build station feature vectors from delay history, graph metrics, and neighbor statistics:

```bash
python main.py --build-features
```

Or directly:

```bash
python -m features.pipeline
```

Outputs:

| Path | Description |
|------|-------------|
| `outputs/features/station_feature_matrix.csv` | Raw station features (delay, centrality, frequency, neighbors) |
| `outputs/features/station_feature_matrix_normalized.csv` | Min-max normalized feature matrix |
| `outputs/features/feature_report.json` | Feature columns, normalization stats, summary |

Features include historical delay count/total, average delay, delay variance, train frequency, graph centralities, and neighbor statistics.

## Project Structure

```
railway-ai/
├── config/              # Settings and logging (Phase 1)
│   ├── settings.py
│   └── logging_config.py
├── config.py            # Root re-export of config package
├── data/                # Raw and processed data (Phase 2+)
├── dataset/             # Merged clean datasets (Phase 2+)
├── graph/               # NetworkX graph construction (Phase 3+)
├── preprocessing/       # Data cleaning modules (Phase 2+)
├── features/            # Feature engineering (Phase 4+)
├── models/              # ML and GNN models (Phases 5-6+)
├── recommendation/      # Recommendation engine (Phase 7+)
├── dashboard/           # Streamlit app (Phase 9+)
├── outputs/             # Logs, exports, artifacts
├── utils/               # Shared helpers
├── main.py              # Application entry point
├── requirements.txt
├── .env.example
└── README.md
```

Module folders under `models/`, `recommendation/`, etc. are reserved for future phases. Phase 2 code lives under `preprocessing/`; Phase 3 under `graph/`; Phase 4 under `features/`.

## License

Add your license here.
