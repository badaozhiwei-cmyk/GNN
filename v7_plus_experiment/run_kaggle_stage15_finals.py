"""
run_kaggle_stage15_finals.py — One-Click Kaggle GPU Runner for V7-Plus Stage 1.5 Finals
=======================================================================================
Runs the 4 Stage 1.5 finalist configs (F1..F4) with:
  - Fixed Shared+Rat1P+Mreduced_12+LayerNorm+Xavier base
  - lr=5e-4, 3-epoch linear warmup + cosine annealing, min_epoch=10
  - 3 seeds (42, 43, 44) across LORO-R32, LORO-R134a, Clean-B1 (36 runs total)
  - Automatic Stage 1.5 4-gate admission check & zip packaging for Kaggle download.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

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


def print_stage15_gate_check(out_dir: Path) -> None:
    sum_csv = out_dir / "pilot_summary_mean_sd.csv"
    if not sum_csv.is_file():
        return
    df = pd.read_csv(sum_csv)
    if df.empty:
        return

    print("\n" + "=" * 80)
    print("  STAGE 1.5 ADMISSION GATE CHECK (All 4 Gates Must Pass)")
    print("=" * 80)
    rows = []
    for cfg_name, grp in df.groupby("config", sort=False):
        r32 = grp[grp["task"] == "LORO-R32"]
        r134a = grp[grp["task"] == "LORO-R134a"]
        b1 = grp[grp["task"] == "Clean-B1"]

        r32_mae = float(r32["test_mae_raw_mean"].iloc[0]) if len(r32) else float("nan")
        r32_std = float(r32["test_mae_raw_std"].iloc[0]) if len(r32) else float("nan")
        r134a_mae = float(r134a["test_mae_raw_mean"].iloc[0]) if len(r134a) else float("nan")
        b1_mae = float(b1["test_mae_raw_mean"].iloc[0]) if len(b1) else float("nan")

        min_ep = int(grp["best_epoch_min"].min()) if "best_epoch_min" in grp.columns else 0
        min_grel = float(grp["graph_reliance_ratio_mean"].min()) if "graph_reliance_ratio_mean" in grp.columns else 0.0
        total_viol = float((grp["viol_lt0_mean"] + grp["viol_gt1_mean"]).sum())

        g1_sd = pd.notna(r32_std) and (r32_std < 0.015)
        g2_ep = min_ep >= 10
        g3_rel = min_grel >= 0.15
        g4_viol = total_viol == 0.0
        passed = g1_sd and g2_ep and g3_rel and g4_viol

        rows.append({
            "config": cfg_name,
            "R32_MAE": round(r32_mae, 4),
            "R32_SD": round(r32_std, 4),
            "R134a_MAE": round(r134a_mae, 4),
            "B1_MAE": round(b1_mae, 4),
            "min_best_ep": min_ep,
            "min_graph_rel": f"{min_grel * 100:.1f}%",
            "viol": int(total_viol),
            "PASS": "YES" if passed else "NO",
        })
    gate_df = pd.DataFrame(rows)
    print(gate_df.to_string(index=False))
    gate_df.to_csv(out_dir / "stage15_gate_check.csv", index=False)


def main():
    default_out = "v7_plus_experiment/stage15_results" if IN_SUBDIR else "stage15_results"
    parser = argparse.ArgumentParser(description="Kaggle GPU Orchestrator for V7-Plus Stage 1.5 Finals")
    parser.add_argument("--tasks", type=str, default="LORO-R32,LORO-R134a,Clean-B1")
    parser.add_argument(
        "--configs",
        type=str,
        default=",".join([
            "F1_Shared1p26M_Rat1P_LR5e4_MD15",
            "F2_Shared1p26M_Rat1P_LR5e4_MD30",
            "F3_Shared1p26M_Rat1P_LR5e4_MD40",
            "F4_Slim429k_Rat1P_LR5e4_MD25",
        ]),
    )
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--min_epoch", type=int, default=10)
    parser.add_argument("--output_dir", type=str, default=default_out)
    parser.add_argument("--zip_name", type=str, default="v7_plus_stage15_finals_results.zip")
    parser.add_argument("--include_ckpts", action="store_true", help="Include .pth weights inside download zip (larger)")
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    print("=" * 80)
    print("  V7-PLUS STAGE 1.5 FINALS (KAGGLE GPU RUNNER)")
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
        "--warmup_epochs", str(args.warmup_epochs),
        "--min_epoch", str(args.min_epoch),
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
    print_stage15_gate_check(out_dir)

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
        for fname in ("pilot_decision_report.md", "pilot_summary_mean_sd.csv", "stage15_gate_check.csv"):
            fpath = out_dir / fname
            if fpath.is_file():
                shutil.copy2(fpath, kaggle_working / fname)
        print(f"  Copied download bundle to /kaggle/working/{args.zip_name}")

    elapsed_min = (time.time() - t0) / 60.0
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nDone in {elapsed_min:.2f} min! Packed {packed_count} files into {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
