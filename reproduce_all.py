"""
Paper 1: Master Reproducibility & Verification Script
====================================================
Verifies all saved real-experiment outputs (.npz predictions, confusion matrices,
Holm-Bonferroni statistics) and regenerates all publication figures from real
experimental artifacts.

Usage:
    python reproduce_all.py                 # Verify + regenerate all figures
    python reproduce_all.py --skip-figs     # Verify numerical consistency only
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Paper1_ReproduceAll")

PROJECT_ROOT = Path(__file__).parent.resolve()


def run_step(step_name: str, script_name: str) -> None:
    logger.info("=" * 70)
    logger.info("Executing Step: %s (%s)", step_name, script_name)
    logger.info("=" * 70)
    script_path = PROJECT_ROOT / script_name
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.error("Step failed: %s\nStderr:\n%s", step_name, result.stderr)
        sys.exit(result.returncode)
    if result.stdout.strip():
        logger.info("%s", result.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Wav-KambaNet Master Reproducibility Pipeline")
    parser.add_argument("--skip-figs", action="store_true", help="Only run numerical verification and summary.")
    args = parser.parse_args()

    logger.info("Starting Paper 1 (Wav-KambaNet v2.2) Verification & Figure Pipeline...")

    run_step("1. Verify Exact Numerical Consistency Across All Saved .npz Predictions", "scripts/verify_consistency.py")
    run_step("2. Print Verified Real-Experiment Benchmark & Ablation Summary", "scripts/print_summary.py")

    if not args.skip_figs:
        run_step("3. Generate Visual Architecture Diagrams (Fig1 & Fig2)", "scripts/generate_visual_architecture_figs.py")
        run_step("4. Generate All Real-Data Publication Figures (Fig3 - Fig7)", "scripts/generate_all_real_figures.py")

    logger.info("=" * 70)
    logger.info("All Paper 1 Checks & Figures Successfully Reproduced!")
    logger.info("Verified outputs: %s", PROJECT_ROOT / "results" / "real_experiments")
    logger.info("Publication figures: %s", PROJECT_ROOT / "results" / "figures_v2")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
