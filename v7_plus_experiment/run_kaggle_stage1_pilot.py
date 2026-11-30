"""
run_kaggle_stage1_pilot.py — One-Click Kaggle GPU Runner for V7-Plus Stage 1 Pilot
==================================================================================
Works directly after `git clone` (run from repo root as `python v7_plus_experiment/run_kaggle_stage1_pilot.py`)
as well as inside flattened bundles. Auto-installs torch_geometric if missing, runs all 7 controlled
Stage 1 configs (P0..P5b) across LORO-R32, LORO-R134a, and Clean-B1, and zips results cleanly.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
if (HERE / "processed_tri_data_hfc2739" / "meta_info.csv").is_file():
    REPO_ROOT = HERE
    IN_SUBDIR = False
else:
    REPO_ROOT = HERE.parent
    IN_SUBDIR = True


def ensure_pyg():
    try:
        import torch_geometric  # noqa: F401
        print("  [OK] torch_geometric ready.")
    except ImportError:
        print("  [SETUP] Installing torch_geometric...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)


def main():
    default_out = "v7_plus_experiment/pilot_results" if IN_SUBDIR else "output_results"
    parser = argparse.ArgumentParser(description="Kaggle GPU Orchestrator for V7-Plus Stage 1 Pilot")
    parser.add_argument("--tasks", type=str, default="LORO-R32,LORO-R134a,Clean-B1")
    parser.add_argument(
        "--configs",
        type=str,
        default=",".join([
            "P0_Anchor_V7A_Orig",
            "P1_Shared1p26M_Mred12_Henry",
            "P2_Shared1p26M_Mred12_Rat1P",
            "P3_Shared1p26M_Mred12_V7B_Rat1P",
            "P4_Shared1p26M_Thermo5_Rat1P",
            "P5_UltraSlim429k_Mred12_Rat1P",
            "P5b_ResPhysics_Mred12_Rat1P",
        ]),
    )
    parser.add_argument("--seeds", type=str, default="42,43")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output_dir", type=str, default=default_out)
    parser.add_argument("--zip_name", type=str, default="v7_plus_stage1_pilot_results.zip")
    parser.add_argument("--include_ckpts", action="store_true", help="Include .pth weights inside download zip (larger)")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    print("=" * 80)
    print("  V7-PLUS STAGE 1 PILOT (KAGGLE GPU RUNNER)")
    print(f"  REPO_ROOT: {REPO_ROOT}")
    print("=" * 80)
    ensure_pyg()

    import torch
    print(f"  PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  WARNING: CUDA unavailable, running on CPU.")

    t0 = time.time()
    cmd = [
        sys.executable, str(HERE / "run_v7_plus_pilot.py"),
        "--tasks", args.tasks,
        "--configs", args.configs,
        "--seeds", args.seeds,
        "--epoch", str(args.epoch),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--output_dir", args.output_dir,
    ]
    if not args.no_resume:
        cmd.append("--resume")

    print("\nExecuting:", " ".join(cmd), "\n")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    out_arg = Path(args.output_dir)
    out_dir = out_arg if out_arg.is_absolute() else (REPO_ROOT / out_arg)
    report_path = out_dir / "pilot_decision_report.md"
    if report_path.is_file():
        print("\n" + report_path.read_text(encoding="utf-8"))

    zip_path = REPO_ROOT / args.zip_name
    packed_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            if not args.include_ckpts and f.suffix == ".pth":
                continue
            zf.write(f, arcname=f.relative_to(out_dir))
            packed_count += 1

    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir() and zip_path.parent != kaggle_working:
        shutil.copy2(zip_path, kaggle_working / args.zip_name)
        if report_path.is_file():
            shutil.copy2(report_path, kaggle_working / "pilot_decision_report.md")
        sum_csv = out_dir / "pilot_summary_mean_sd.csv"
        if sum_csv.is_file():
            shutil.copy2(sum_csv, kaggle_working / "pilot_summary_mean_sd.csv")
        print(f"  Copied download bundle to /kaggle/working/{args.zip_name}")

    elapsed_min = (time.time() - t0) / 60.0
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nDone in {elapsed_min:.2f} min! Packed {packed_count} files into {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
