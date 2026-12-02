"""
run_kaggle_clean_c1_and_xai.py — One-Click Kaggle GPU Runner for Clean-C1 + XAI
===============================================================================
Runs Clean-C1 (V6-Henry, F1, F4 x 5 seeds) + LORO-R32/R134a (F1, F4 x 3 seeds)
with full checkpoint saving (.pth + scalers.pkl) and XAI extraction (Attention + 24-step IG + R_faith).
Packages everything including .pth checkpoints into v7_plus_clean_c1_and_xai_results.zip.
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
    parser = argparse.ArgumentParser(description="Kaggle GPU Orchestrator for Clean-C1 + XAI / Fix Verify")
    parser.add_argument("--mode", choices=["clean_c1_xai", "fix_verify", "v6_ood_bench"], default="clean_c1_xai")
    parser.add_argument("--c1_seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--xai_loro_seeds", type=str, default="42,43,44")
    parser.add_argument("--loro_refs", type=str, default="R32,R134a")
    parser.add_argument("--hfc_seeds", type=str, default="42,43,44")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--ig_steps", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--zip_name", type=str, default="")
    parser.add_argument("--no_include_ckpts", action="store_true", help="Exclude .pth checkpoints if smaller zip needed")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    if not args.output_dir:
        base_folder = {
            "fix_verify": "fix_verify_results",
            "v6_ood_bench": "v6_ood_bench_results",
        }.get(args.mode, "clean_c1_xai_results")
        args.output_dir = f"v7_plus_experiment/{base_folder}" if IN_SUBDIR else base_folder
    if not args.zip_name:
        args.zip_name = {
            "fix_verify": "v7_plus_fix_verify_results.zip",
            "v6_ood_bench": "v7_plus_v6_ood_bench_results.zip",
        }.get(args.mode, "v7_plus_clean_c1_and_xai_results.zip")

    print("=" * 80)
    print(f"  V7-PLUS RUNNER (MODE={args.mode}) — KAGGLE GPU")
    print(f"  REPO_ROOT: {REPO_ROOT}")
    print("=" * 80)
    ensure_pyg()

    import torch
    print(f"  PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    t0 = time.time()
    cmd = [
        sys.executable, str(HERE / "run_v7_plus_clean_c1_and_xai.py"),
        "--mode", args.mode,
        "--c1_seeds", args.c1_seeds,
        "--xai_loro_seeds", args.xai_loro_seeds,
        "--loro_refs", args.loro_refs,
        "--hfc_seeds", args.hfc_seeds,
        "--epoch", str(args.epoch),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--ig_steps", str(args.ig_steps),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--output_dir", args.output_dir,
    ]
    if not args.no_resume:
        cmd.append("--resume")

    print("\nExecuting:", " ".join(cmd), "\n")
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    out_arg = Path(args.output_dir)
    out_dir = out_arg if out_arg.is_absolute() else (REPO_ROOT / out_arg)
    report_path = out_dir / "clean_c1_and_xai_report.md"
    if report_path.is_file():
        print("\n" + report_path.read_text(encoding="utf-8"))

    zip_path = REPO_ROOT / args.zip_name
    packed_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            if args.no_include_ckpts and f.suffix == ".pth":
                continue
            zf.write(f, arcname=f.relative_to(out_dir))
            packed_count += 1

    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir() and zip_path.parent != kaggle_working:
        shutil.copy2(zip_path, kaggle_working / args.zip_name)
        for fname in ("clean_c1_and_xai_report.md", "summary_mean_sd.csv", "runs_raw.csv"):
            fpath = out_dir / fname
            if fpath.is_file():
                shutil.copy2(fpath, kaggle_working / fname)
        print(f"  Copied download bundle to /kaggle/working/{args.zip_name}")

    elapsed_min = (time.time() - t0) / 60.0
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nDone in {elapsed_min:.2f} min! Packed {packed_count} files into {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
