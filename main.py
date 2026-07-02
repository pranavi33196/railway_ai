"""Entry point for the Railway Intelligent Recommendation System."""

from __future__ import annotations

import argparse
import sys

from config import AppSettings, get_log_file_path, setup_logging
from utils import ensure_directories, validate_existing_directories


def validate_environment(settings: AppSettings) -> None:
    """Ensure required directories exist and report missing optional paths."""
    import logging

    created = ensure_directories(*settings.required_directories)
    missing_phase_dirs = validate_existing_directories(*settings.phase_directories)
    log = logging.getLogger("railway_ai")

    if created:
        log.info("Created directories: %s", ", ".join(str(path) for path in created))

    if missing_phase_dirs:
        log.debug(
            "Reserved module directories not yet populated: %s",
            ", ".join(path.name for path in missing_phase_dirs if path.name != "preprocessing"),
        )

    if not settings.data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {settings.data_dir}")


def print_phase_status(settings: AppSettings) -> None:
    """Log project metadata and current phase readiness."""
    import logging

    log = logging.getLogger("railway_ai")
    log_file = get_log_file_path(settings)

    log.info("=" * 60)
    log.info("%s", settings.project_name)
    log.info("Current phase: %s", settings.project_phase)
    log.info("Base directory: %s", settings.base_dir)
    log.info("Data directory: %s", settings.data_dir)
    log.info("Processed data directory: %s", settings.processed_dir)
    log.info("Dataset directory: %s", settings.dataset_dir)
    log.info("Output directory: %s", settings.output_dir)
    log.info("Log directory: %s", settings.log_dir)
    if log_file:
        log.info("Log file: %s", log_file)
    log.info("-" * 60)
    log.info("Phase 1 complete: configuration, logging, and paths are ready.")
    log.info("Phase 2 complete: run with --run-pipeline to load, clean, and merge datasets.")
    log.info("Phase 3 complete: run with --build-graph to construct the railway network graph.")
    log.info("Phase 4 complete: run with --build-features to engineer station feature vectors.")
    log.info("Phase 5 complete: run with --train-model to train the Random Forest baseline model.")
    log.info("Phase 6 complete: run with --train-gnn to train GCN/GraphSAGE and export station embeddings.")
    log.info("Phase 11 (DSS) complete: run with --run-dss to evaluate the network risks.")
    log.info("Phase 11 (Command Center): run with --dashboard to launch the UI")
    log.info("=" * 60)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Railway Intelligent Recommendation System")
    parser.add_argument(
        "--run-pipeline",
        action="store_true",
        help="Run the Phase 2 data preprocessing pipeline.",
    )
    parser.add_argument(
        "--build-graph",
        action="store_true",
        help="Run the Phase 3 graph construction pipeline.",
    )
    parser.add_argument(
        "--build-features",
        action="store_true",
        help="Run the Phase 4 feature engineering pipeline.",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Run the Phase 5 baseline model training pipeline.",
    )
    parser.add_argument(
        "--train-gnn",
        action="store_true",
        help="Run the Phase 6 GNN training pipeline (GCN or GraphSAGE).",
    )
    parser.add_argument(
        "--gnn-model",
        type=str,
        default="gcn",
        choices=["gcn", "sage"],
        help="GNN architecture to use: 'gcn' (default) or 'sage'.",
    )
    # ── Phase 11: DSS ────────────────────────────────────────────────────────
    parser.add_argument(
        "--run-dss",
        action="store_true",
        help="Run the Decision Support System over the network.",
    )
    # ── Command Center Dashboard ─────────────────────────────────────────────
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Railway Authority Command Center.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Initialize the application and optionally run the data pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = AppSettings.from_env()
    setup_logging(settings)

    try:
        validate_environment(settings)
        if args.run_pipeline:
            from preprocessing.pipeline import run_pipeline

            print_phase_status(settings)
            return run_pipeline(settings)
        if args.build_graph:
            from graph.pipeline import run_graph_pipeline

            print_phase_status(settings)
            return run_graph_pipeline(settings)
        if args.build_features:
            from features.pipeline import run_feature_pipeline

            print_phase_status(settings)
            return run_feature_pipeline(settings)
        if args.train_model:
            from models.pipeline import run_model_pipeline

            print_phase_status(settings)
            return run_model_pipeline(settings)
        if args.train_gnn:
            from models.gnn_pipeline import run_gnn_pipeline

            print_phase_status(settings)
            return run_gnn_pipeline(settings, model_type=args.gnn_model)

        if args.run_dss:
            from dss.pipeline import run_dss_pipeline
            print_phase_status(settings)
            run_dss_pipeline(settings)
            return 0
        if args.dashboard:
            import subprocess
            from pathlib import Path

            dashboard_path = Path(__file__).parent / "dashboard" / "app.py"
            print_phase_status(settings)
            import logging
            logging.getLogger("railway_ai").info("Launching Streamlit dashboard...")
            # Running synchronous, will block until Streamlit is closed
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])

        print_phase_status(settings)
    except Exception:
        import logging

        logging.getLogger("railway_ai").exception("Application execution failed.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
