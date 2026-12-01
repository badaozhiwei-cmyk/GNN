"""
run_v7_plus_stage2.py — Stage 2 Full-Scale Evaluation Runner for V7-Plus
=======================================================================
Supports:
  - --batch 2A (default): F1 x 5 seeds (42..46) across:
      * 12-fold 1403-LORO (60 runs)
      * Clean-B1, Clean-B2, Clean-L2 (15 runs)
      * All-HFC (5 runs) + zero-shot evaluation on HFO-1106 & Stage2-599
  - --batch 2B_F4: F4 x 5 seeds across 12-fold 1403-LORO + All-HFC (65 runs)
  - --batch 2B_2739: F1 x 5 seeds across 12-fold 2739-LORO (60 runs)
  - --batch custom: use explicit --tasks and --configs

Outputs:
  - stage2_runs_raw.csv (per-run manifest records)
  - stage2_summary_mean_sd.csv (5-seed Mean +/- SD + 5-seed Ensemble MAE/R2)
  - stage2_decision_report.md (12-fold LORO Macro-MAE, OOD, HFO, Stage2 vs V6 baselines)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
if (HERE / "datasets" / "full_4444_v7" / "meta_info.csv").is_file():
    ROOT = HERE
else:
    ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Dataset_v7_plus import (  # noqa: E402
    DecoupledTriDatasetV7Plus,
    build_2739_loro_split,
    build_all_hfc_split,
    build_clean_b1_split,
    build_clean_b2_split,
    build_clean_l2_split,
    build_exact_1403_to_2739_map,
    build_mapped_1403_loro_split,
    get_v7_plus_dataloader,
)
from Model_v7_plus import IL_GAT_v7_Plus  # noqa: E402
from run_v7_plus_pilot import (  # noqa: E402
    PILOT_CONFIGS,
    evaluate_with_reliance,
    run_single,
    set_seed,
)

ALL_12_REFS = [
    "R125", "R134", "R134a", "R143a", "R152a", "R161",
    "R227ea", "R23", "R236fa", "R245fa", "R32", "R41",
]
LORO_1403_TASKS = [f"LORO-{r}" for r in ALL_12_REFS]
LORO_2739_TASKS = [f"LORO2739-{r}" for r in ALL_12_REFS]


def load_1403_mapping(meta_2739: pd.DataFrame, lbl_2739: np.ndarray) -> np.ndarray:
    map_json = HERE / "v6_1403_to_2739_mapping.json"
    v6_dir = ROOT / "processed_tri_data_v6_2x2"
    if (v6_dir / "meta_info.csv").is_file() and (v6_dir / "label.npy").is_file():
        meta_1403 = pd.read_csv(v6_dir / "meta_info.csv")
        lbl_1403 = np.load(v6_dir / "label.npy", allow_pickle=True)
        mapped = build_exact_1403_to_2739_map(meta_1403, meta_2739, lbl_1403, lbl_2739)
        if map_json.is_file():
            frozen = json.loads(map_json.read_text(encoding="utf-8"))
            assert frozen["mapped_indices"] == mapped.tolist(), "Frozen 1403->2739 JSON disagrees!"
        return mapped
    if map_json.is_file():
        frozen = json.loads(map_json.read_text(encoding="utf-8"))
        mapped = np.asarray(frozen["mapped_indices"], dtype=np.int64)
        assert len(mapped) == 1403 and len(set(mapped.tolist())) == 1403
        assert meta_2739.iloc[mapped]["refrigerant"].astype(str).tolist() == frozen["refrigerants"]
        return mapped
    raise FileNotFoundError("Neither processed_tri_data_v6_2x2 nor v6_1403_to_2739_mapping.json found!")


def run_all_hfc_and_zeroshot(
    cfg_name: str,
    cfg: dict,
    seed: int,
    hfc_split: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    raw_data_4444: np.ndarray,
    raw_label_4444: np.ndarray,
    meta_4444: pd.DataFrame,
    mol_cache: dict,
    args,
    out_base: Path,
) -> list[dict]:
    """Train on All-HFC (0..2738) and run zero-shot evaluation on HFO-1106 and Stage2-599."""
    tr_idx, va_idx, hfo_idx, s2_idx = hfc_split
    hfc_run_dir = out_base / "All-HFC" / f"{cfg_name}_seed{seed}"
    hfo_run_dir = out_base / "HFO-1106" / f"{cfg_name}_seed{seed}"
    s2_run_dir = out_base / "Stage2-599" / f"{cfg_name}_seed{seed}"

    if (
        getattr(args, "resume", False)
        and (hfc_run_dir / "manifest.json").is_file()
        and (hfo_run_dir / "manifest.json").is_file()
        and (hfo_run_dir / "test_predictions.csv").is_file()
        and (s2_run_dir / "manifest.json").is_file()
        and (s2_run_dir / "test_predictions.csv").is_file()
    ):
        r_hfo = json.loads((hfo_run_dir / "manifest.json").read_text(encoding="utf-8"))
        r_s2 = json.loads((s2_run_dir / "manifest.json").read_text(encoding="utf-8"))
        print(
            f"  [RESUME] Skipping completed All-HFC -> HFO ({r_hfo['test_mae_raw']}) "
            f"& Stage2 ({r_s2['test_mae_raw']}) | {cfg_name} | seed={seed}"
        )
        return [r_hfo, r_s2]

    # Train using run_single on All-HFC (evaluating va_idx as dummy test, then run HFO & Stage2)
    hfc_rec = run_single(
        "All-HFC", cfg_name, cfg, seed, (tr_idx, va_idx, va_idx),
        raw_data_4444, raw_label_4444, meta_4444, mol_cache, args, out_base,
    )

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    fmode = cfg["feature_mode"]
    ds_tr = DecoupledTriDatasetV7Plus(raw_data_4444, raw_label_4444, tr_idx, feature_mode=fmode, mol_cache=mol_cache)
    scalers = ds_tr.fit_scalers()
    ds_tr.apply_scalers(scalers)

    model_args = {**cfg, "state_dim": ds_tr.state_dim, "desc_dim": ds_tr.desc_dim, "dropout_rate": 0.2}
    model = IL_GAT_v7_Plus(model_args).to(device)
    state_dict = torch.load(hfc_run_dir / "best_model.pth", map_location=device)
    model.load_state_dict(state_dict)
    criterion = nn.HuberLoss(delta=0.05)

    out_records = []
    for zs_name, zs_idx, zs_dir in [
        ("HFO-1106", hfo_idx, hfo_run_dir),
        ("Stage2-599", s2_idx, s2_run_dir),
    ]:
        zs_dir.mkdir(parents=True, exist_ok=True)
        ds_zs = DecoupledTriDatasetV7Plus(raw_data_4444, raw_label_4444, zs_idx, feature_mode=fmode, mol_cache=mol_cache)
        ds_zs.apply_scalers(scalers)
        zs_loader = get_v7_plus_dataloader(ds_zs, batch_size=args.batch_size, shuffle=False)
        meta_zs = meta_4444.iloc[zs_idx].reset_index(drop=True)
        zs_m, zs_df = evaluate_with_reliance(model, zs_loader, criterion, device, meta_zs, compute_reliance=True)
        zs_df.to_csv(zs_dir / "test_predictions.csv", index=False)

        rec = {
            "task": zs_name,
            "config": cfg_name,
            "seed": seed,
            "n_params": hfc_rec["n_params"],
            "feature_mode": fmode,
            "head_type": cfg["head_type"],
            "best_epoch": hfc_rec["best_epoch"],
            "epochs_run": hfc_rec["epochs_run"],
            "sec_total": hfc_rec["sec_total"],
            "sec_per_epoch": hfc_rec["sec_per_epoch"],
            "train_loss_at_best": hfc_rec["train_loss_at_best"],
            "val_loss_best": hfc_rec["val_loss_best"],
            "val_mae_raw": hfc_rec["val_mae_raw"],
            "train_val_loss_gap": hfc_rec["train_val_loss_gap"],
            "test_mae_raw": round(zs_m["mae_raw"], 5),
            "test_r2_raw": round(zs_m["r2_raw"], 5),
            "test_mae_clip": round(zs_m["mae_clip"], 5),
            "test_r2_clip": round(zs_m["r2_clip"], 5),
            "test_bias_raw": round(zs_m["bias_raw"], 5),
            "viol_lt0": zs_m["viol_lt0"],
            "viol_gt1": zs_m["viol_gt1"],
            "max_pred": round(zs_m["max_pred"], 4),
            "dy_graph_mean": round(zs_m.get("dy_graph_mean", 0.0), 5),
            "dy_desc_mean": round(zs_m.get("dy_desc_mean", 0.0), 5),
            "graph_reliance_ratio": round(zs_m.get("graph_reliance_ratio", 0.0), 4),
        }
        (zs_dir / "manifest.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  [{zs_name} | {cfg_name} | s{seed}] test_MAE_raw={rec['test_mae_raw']:.4f} "
            f"R2={rec['test_r2_raw']:.4f} viol={rec['viol_lt0']+rec['viol_gt1']} "
            f"g_rel={rec['graph_reliance_ratio']*100:.1f}%"
        )
        out_records.append(rec)
    return out_records


def compute_ensemble_metrics(out_base: Path, task_name: str, cfg_name: str, seeds: list[int]) -> dict[str, float]:
    grp_cols = ["cation", "anion", "refrigerant", "T_K", "P_MPa"]
    dfs = []
    for s in seeds:
        p = out_base / task_name / f"{cfg_name}_seed{s}" / "test_predictions.csv"
        if p.is_file():
            dfs.append(pd.read_csv(p))
    if not dfs:
        return {}
    m = dfs[0][grp_cols + ["y_true"]].copy()
    m["y_pred_raw"] = np.mean([d["y_pred_raw"].to_numpy() for d in dfs], axis=0)
    st = m.groupby(grp_cols, as_index=False, sort=False).mean(numeric_only=True)
    yt = st["y_true"].to_numpy(dtype=np.float64)
    yp = st["y_pred_raw"].to_numpy(dtype=np.float64)
    yp_c = np.clip(yp, 0.0, 1.0)
    return {
        "ens_mae_raw": float(mean_absolute_error(yt, yp)),
        "ens_r2_raw": float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 1e-12 else float("nan"),
        "ens_mae_clip": float(mean_absolute_error(yt, yp_c)),
        "ens_r2_clip": float(r2_score(yt, yp_c)) if len(yt) > 1 and np.var(yt) > 1e-12 else float("nan"),
        "ens_viol": int(np.sum((yp < 0.0) | (yp > 1.0))),
    }


def generate_stage2_summary(df: pd.DataFrame, out_base: Path) -> None:
    if df.empty:
        return
    metric_cols = [
        c for c in [
            "test_mae_raw", "test_r2_raw", "test_mae_clip", "test_r2_clip",
            "test_bias_raw", "val_mae_raw", "train_val_loss_gap", "best_epoch",
            "viol_lt0", "viol_gt1", "graph_reliance_ratio", "sec_total",
        ] if c in df.columns
    ]
    rows = []
    for (task, config), grp in df.groupby(["task", "config"], sort=False):
        seeds = grp["seed"].astype(int).tolist()
        r = {
            "task": task,
            "config": config,
            "n_seeds": int(len(grp)),
            "n_params": int(grp["n_params"].iloc[0]),
            "feature_mode": str(grp["feature_mode"].iloc[0]),
            "head_type": str(grp["head_type"].iloc[0]),
        }
        for col in metric_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            r[f"{col}_mean"] = float(np.mean(vals))
            r[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        if "best_epoch" in grp.columns:
            r["best_epoch_min"] = int(grp["best_epoch"].min())
        ens = compute_ensemble_metrics(out_base, task, config, seeds)
        r.update(ens)
        rows.append(r)

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(out_base / "stage2_summary_mean_sd.csv", index=False)

    md_lines = ["# V7-Plus Stage 2 Evaluation Summary\n"]
    for cfg_name, cdf in sum_df.groupby("config", sort=False):
        md_lines.append(f"## Config: `{cfg_name}`\n")
        loro_1403 = cdf[cdf["task"].str.startswith("LORO-")]
        if not loro_1403.empty:
            md_lines.append(
                f"- **12-Fold 1403-LORO Macro-MAE (Mean across seeds)**: "
                f"`{loro_1403['test_mae_raw_mean'].mean():.5f}` raw / "
                f"`{loro_1403['test_mae_clip_mean'].mean():.5f}` clip "
                f"(V6 Henry baseline: `0.04905` raw / `0.04807` clip)\n"
                f"- **12-Fold 1403-LORO Macro-MAE (5-Seed Ensemble)**: "
                f"`{loro_1403['ens_mae_raw'].mean():.5f}` raw / "
                f"`{loro_1403['ens_mae_clip'].mean():.5f}` clip\n"
            )
        loro_2739 = cdf[cdf["task"].str.startswith("LORO2739-")]
        if not loro_2739.empty:
            md_lines.append(
                f"- **12-Fold 2739-LORO Macro-MAE (Mean)**: `{loro_2739['test_mae_raw_mean'].mean():.5f}` | "
                f"**Ensemble**: `{loro_2739['ens_mae_raw'].mean():.5f}`\n"
            )
        cols = [
            "task", "n_seeds", "test_mae_raw_mean", "test_mae_raw_std",
            "ens_mae_raw", "ens_r2_raw", "best_epoch_min",
            "viol_lt0_mean", "viol_gt1_mean", "graph_reliance_ratio_mean",
        ]
        avail = [c for c in cols if c in cdf.columns]
        md_lines.append("```text\n" + cdf[avail].to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n")
    (out_base / "stage2_decision_report.md").write_text("\n".join(md_lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Full-Scale Evaluation Runner for V7-Plus")
    parser.add_argument("--batch", choices=["2A", "2B_probe", "2B_F0", "2B_F4", "2B_2739", "custom"], default="2A")
    parser.add_argument("--tasks", type=str, default="")
    parser.add_argument("--configs", type=str, default="")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--min_epoch", type=int, default=10)
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_dir", type=str, default="v7_plus_experiment/stage2_batch2A_results")
    args = parser.parse_args()

    if args.batch == "2A":
        default_tasks = LORO_1403_TASKS + ["Clean-B1", "Clean-B2", "Clean-L2", "All-HFC"]
        default_configs = ["F1_Shared1p26M_Rat1P_LR5e4_MD15"]
    elif args.batch == "2B_probe":
        default_tasks = ["All-HFC"]
        default_configs = ["F0_Shared1p26M_Rat1P_LR5e4_MD00", "F4_Slim429k_Rat1P_LR5e4_MD25"]
    elif args.batch == "2B_F0":
        default_tasks = LORO_1403_TASKS + ["All-HFC"]
        default_configs = ["F0_Shared1p26M_Rat1P_LR5e4_MD00"]
    elif args.batch == "2B_F4":
        default_tasks = LORO_1403_TASKS + ["All-HFC"]
        default_configs = ["F4_Slim429k_Rat1P_LR5e4_MD25"]
    elif args.batch == "2B_2739":
        default_tasks = LORO_2739_TASKS
        default_configs = ["F1_Shared1p26M_Rat1P_LR5e4_MD15"]
    else:
        default_tasks = []
        default_configs = []

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else default_tasks
    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip()] if args.configs else default_configs
    if not task_list or not cfg_list:
        raise ValueError("Empty task_list or cfg_list. Specify --batch or --tasks/--configs.")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if not torch.cuda.is_available() or args.device == "cpu":
        torch.set_num_threads(args.num_threads)

    ds_dir = ROOT / "datasets" / "full_4444_v7"
    raw_data_4444 = np.load(ds_dir / "data.npy", allow_pickle=True)
    raw_label_4444 = np.load(ds_dir / "label.npy", allow_pickle=True)
    meta_4444 = pd.read_csv(ds_dir / "meta_info.csv")

    raw_data_2739 = raw_data_4444[:2739]
    raw_label_2739 = raw_label_4444[:2739]
    meta_2739 = meta_4444.iloc[:2739].reset_index(drop=True)
    assert (meta_2739["sheet"].astype(str) == "Table S3. VLE HFCs").all(), "full_4444_v7[:2739] is not Table S3 HFC!"

    mapped_1403 = load_1403_mapping(meta_2739, raw_label_2739) if any(t.startswith("LORO-") for t in task_list) else None

    out_arg = Path(args.output_dir)
    out_base = out_arg if out_arg.is_absolute() else ROOT / out_arg
    out_base.mkdir(parents=True, exist_ok=True)

    mol_cache: dict = {}
    records: list[dict] = []

    for t in task_list:
        if t.startswith("LORO-"):
            ref = t.replace("LORO-", "")
            sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
            print(f"\n==================== TASK: {t} (tr={len(sp[0])}, va={len(sp[1])}, te={len(sp[2])}) ====================")
            for cfg_name in cfg_list:
                for seed in seeds:
                    rec = run_single(
                        t, cfg_name, PILOT_CONFIGS[cfg_name], seed, sp,
                        raw_data_2739, raw_label_2739, meta_2739, mol_cache, args, out_base,
                    )
                    records.append(rec)
                    pd.DataFrame(records).to_csv(out_base / "stage2_runs_raw.csv", index=False)
        elif t.startswith("LORO2739-"):
            ref = t.replace("LORO2739-", "")
            sp = build_2739_loro_split(ref, meta_2739)
            print(f"\n==================== TASK: {t} (tr={len(sp[0])}, va={len(sp[1])}, te={len(sp[2])}) ====================")
            for cfg_name in cfg_list:
                for seed in seeds:
                    rec = run_single(
                        t, cfg_name, PILOT_CONFIGS[cfg_name], seed, sp,
                        raw_data_2739, raw_label_2739, meta_2739, mol_cache, args, out_base,
                    )
                    records.append(rec)
                    pd.DataFrame(records).to_csv(out_base / "stage2_runs_raw.csv", index=False)
        elif t in ("Clean-B1", "Clean-B2", "Clean-L2"):
            if t == "Clean-B1":
                sp = build_clean_b1_split(ROOT, meta_2739)
            elif t == "Clean-B2":
                sp = build_clean_b2_split(ROOT, meta_2739)
            else:
                sp = build_clean_l2_split(ROOT, meta_2739)
            print(f"\n==================== TASK: {t} (tr={len(sp[0])}, va={len(sp[1])}, te={len(sp[2])}) ====================")
            for cfg_name in cfg_list:
                for seed in seeds:
                    rec = run_single(
                        t, cfg_name, PILOT_CONFIGS[cfg_name], seed, sp,
                        raw_data_2739, raw_label_2739, meta_2739, mol_cache, args, out_base,
                    )
                    records.append(rec)
                    pd.DataFrame(records).to_csv(out_base / "stage2_runs_raw.csv", index=False)
        elif t == "All-HFC":
            hfc_sp = build_all_hfc_split(meta_4444)
            print(
                f"\n==================== TASK: All-HFC -> HFO(1106) & Stage2(599) "
                f"(tr={len(hfc_sp[0])}, va={len(hfc_sp[1])}) ===================="
            )
            for cfg_name in cfg_list:
                for seed in seeds:
                    zs_recs = run_all_hfc_and_zeroshot(
                        cfg_name, PILOT_CONFIGS[cfg_name], seed, hfc_sp,
                        raw_data_4444, raw_label_4444, meta_4444, mol_cache, args, out_base,
                    )
                    records.extend(zs_recs)
                    pd.DataFrame(records).to_csv(out_base / "stage2_runs_raw.csv", index=False)
        else:
            raise ValueError(f"Unknown Stage 2 task '{t}'")

    df = pd.DataFrame(records)
    df.to_csv(out_base / "stage2_runs_raw.csv", index=False)
    generate_stage2_summary(df, out_base)
    print(f"\nSaved Stage 2 raw table to {out_base / 'stage2_runs_raw.csv'}")


if __name__ == "__main__":
    main()
