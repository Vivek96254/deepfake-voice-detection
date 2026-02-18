"""
main.py
-------
Master orchestrator for the deepfake detection comparative study.

Runs all three pipelines sequentially (or selectively), collects results,
prints a comparison table, and saves everything to results/.

Usage
-----
    python main.py --kaggle_path /path/to/asvpoof-2019-dataset
    python main.py --kaggle_path /path --models svm cnn
    python main.py --download
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import yaml

# ─── ensure project root is on sys.path ──────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.training import log_hardware_info, set_seed
from utils.visualization import plot_comparison_table

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Runner helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_config(config_path: Path) -> Dict:
    with open(config_path) as fp:
        return yaml.safe_load(fp)


def _run_svm(
    kaggle_path: str,
    config_dir: Path,
    project_root: Path,
) -> Optional[Dict]:
    from experiments.train_svm import run_svm_experiment

    config = _load_config(config_dir / "svm_config.yaml")
    logger.info("=" * 60)
    logger.info("  MODEL 1 — MFCC + SVM")
    logger.info("=" * 60)
    try:
        return run_svm_experiment(kaggle_path, config, project_root)
    except Exception as exc:
        logger.error("SVM experiment failed: %s", exc, exc_info=True)
        return None


def _run_cnn(
    kaggle_path: str,
    config_dir: Path,
    project_root: Path,
) -> Optional[Dict]:
    from experiments.train_cnn import run_cnn_experiment

    config = _load_config(config_dir / "cnn_config.yaml")
    logger.info("=" * 60)
    logger.info("  MODEL 2 — CNN on Mel Spectrogram")
    logger.info("=" * 60)
    try:
        return run_cnn_experiment(kaggle_path, config, project_root)
    except Exception as exc:
        logger.error("CNN experiment failed: %s", exc, exc_info=True)
        return None


def _run_wav2vec(
    kaggle_path: str,
    config_dir: Path,
    project_root: Path,
) -> Optional[Dict]:
    from experiments.train_wav2vec import run_wav2vec_experiment

    config = _load_config(config_dir / "wav2vec_config.yaml")
    logger.info("=" * 60)
    logger.info("  MODEL 3 — Wav2Vec2 Fine-tuning")
    logger.info("=" * 60)
    try:
        return run_wav2vec_experiment(kaggle_path, config, project_root)
    except Exception as exc:
        logger.error("Wav2Vec2 experiment failed: %s", exc, exc_info=True)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Comparison table (stdout)
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(results_list: List[Dict]) -> None:
    """Pretty-print a comparison table to stdout."""
    if not results_list:
        print("No results to compare.")
        return

    header = (
        f"{'Model':<30} {'Acc@EER':>10} {'AUC':>10} {'EER':>10} "
        f"{'min-DCF':>10} {'Train(s)':>12} {'Size(MB)':>12} {'#Params':>14}"
    )
    sep = "-" * len(header)

    print(f"\n{'─' * 20}  COMPARISON TABLE  {'─' * 20}")
    print(header)
    print(sep)

    for r in results_list:
        print(
            f"{r.get('model','?'):<30} "
            f"{r.get('accuracy_at_eer', r.get('accuracy', 0)):>10.4f} "
            f"{r.get('auc', 0):>10.4f} "
            f"{r.get('eer', 0):>10.4f} "
            f"{r.get('min_dcf', 0):>10.4f} "
            f"{r.get('training_time_seconds', 0):>12.1f} "
            f"{r.get('model_size_mb', 0):>12.2f} "
            f"{r.get('n_params', 0):>14,}"
        )
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    set_seed(42)
    log_hardware_info()

    project_root = PROJECT_ROOT
    config_dir   = project_root / args.config_dir
    results_dir  = project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Dataset path ────────────────────────────────────────────────────────
    if args.download:
        try:
            import kagglehub
            kaggle_path = kagglehub.dataset_download("awsaf49/asvpoof-2019-dataset")
            logger.info("Dataset downloaded to: %s", kaggle_path)
        except Exception as exc:
            logger.error("kagglehub download failed: %s", exc)
            sys.exit(1)
    else:
        kaggle_path = args.kaggle_path

    if not kaggle_path:
        logger.error(
            "No dataset path provided. Use --kaggle_path or --download."
        )
        sys.exit(1)

    # ── Run experiments ──────────────────────────────────────────────────────
    models_to_run = [m.lower() for m in args.models]
    all_results: List[Dict] = []

    runners = {
        "svm":     _run_svm,
        "cnn":     _run_cnn,
        "wav2vec": _run_wav2vec,
    }

    for model_key in ["svm", "cnn", "wav2vec"]:
        if model_key in models_to_run:
            result = runners[model_key](kaggle_path, config_dir, project_root)
            if result is not None:
                all_results.append(result)

    # ── Comparison table ─────────────────────────────────────────────────────
    if all_results:
        print_comparison_table(all_results)

        combined_path = results_dir / "all_results.json"
        with open(combined_path, "w") as fp:
            json.dump(all_results, fp, indent=2)
        logger.info("Combined results saved to %s", combined_path)

        plot_comparison_table(
            results_list=all_results,
            save_path=results_dir / "plots" / "comparison_table.png",
        )
    else:
        logger.warning("No results collected — all experiments may have failed.")

    logger.info("All experiments complete.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Comparative Analysis of Classical, Spectrogram-Based, "
            "and Self-Supervised Models for Deepfake Voice Detection"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--kaggle_path", type=str, default=None,
        help="Path to the ASVspoof 2019 dataset root.",
    )
    parser.add_argument(
        "--download", action="store_true", default=False,
        help="Automatically download the dataset via kagglehub.",
    )
    parser.add_argument(
        "--models", nargs="+", default=["svm", "cnn", "wav2vec"],
        choices=["svm", "cnn", "wav2vec"],
        help="Which model(s) to train and evaluate.",
    )
    parser.add_argument(
        "--config_dir", type=str, default="configs",
        help="Directory containing *.yaml config files.",
    )
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    _args = _parse_args()

    # Ensure results dir exists BEFORE creating the FileHandler
    (PROJECT_ROOT / "results").mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, _args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                PROJECT_ROOT / "results" / "experiment.log",
                mode="a",
                encoding="utf-8",
            ),
        ],
    )
    main(_args)
