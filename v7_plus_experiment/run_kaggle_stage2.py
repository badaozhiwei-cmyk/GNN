"""
run_kaggle_stage2.py — One-Click Kaggle GPU Runner for V7-Plus Stage 2
======================================================================
Default (--batch 2A):
  Runs F1_Shared1p26M_Rat1P_LR5e4_MD15 across 5 seeds (42..46):
    - 12-fold 1403-LORO (60 runs)
    - Clean-B1, Clean-B2, Clean-L2 (15 runs)
    - All-HFC (5 runs) + zero-shot inference on HFO-1106 & Stage2-599
  Total: 80 training runs (~1.1 - 1.9 h on T4 GPU), with --resume support.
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
if (HERE / "datasets" / "full_4444_v7" / "meta_info.csv").is_file():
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
    parser = argparse.ArgumentParser(description="Kaggle GPU Orchestrator for V7-Plus Stage 2")
    parser.add_argument("--batch", choices=["2A", "2B_probe", "2B_F0", "2B_F4", "2B_2739", "custom"], default="2A")
    parser.add_argument("--tasks", type=str, default="")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--zip_name", type=str, default="")
    parser.add_argument("--include_ckpts", action="store_true")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    out_dir_str = args.output_dir or (
        f"v7_plus_experiment/stage2_batch{args.batch}_results" if IN_SUBDIR else f"stage2_batch{args.batch}_results"
    )
    zip_name = args.zip_name or f"v7_plus_stage2_batch{args.batch}_results.zip"

    print("=" * 80)
    print(f"  V7-PLUS STAGE 2 (BATCH {args.batch}) — KAGGLE GPU RUNNER")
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
        sys.executable, str(HERE / "run_v7_plus_stage2.py"),
        "--batch", args.batch,
        "--seeds", args.seeds,
        "--epoch", str(args.epoch),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--output_dir", out_dir_str,
    ]
    if args.tasks:
        cmd.extend(["--tasks", args.tasks])
    if args.configs:
        cmd.extend(["--configs", args.configs])
    if not args.no_resume:
        cmd.append("--resume")

    print("\nExecuting:", " ".join(cmd), "\n")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    out_arg = Path(out_dir_str)
    out_dir = out_arg if out_arg.is_absolute() else (REPO_ROOT / out_arg)
    report_path = out_dir / "stage2_decision_report.md"
    if report_path.is_file():
        print("\n" + report_path.read_text(encoding="utf-8"))

    zip_path = REPO_ROOT / zip_name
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
        shutil.copy2(zip_path, kaggle_working / zip_name)
        for fname in ("stage2_decision_report.md", "stage2_summary_mean_sd.csv", "stage2_runs_raw.csv"):
            fpath = out_dir / fname
            if fpath.is_file():
                shutil.copy2(fpath, kaggle_working / fname)
        print(f"  Copied download bundle to /kaggle/working/{zip_name}")

    elapsed_min = (time.time() - t0) / 60.0
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nDone in {elapsed_min:.2f} min! Packed {packed_count} files into {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
