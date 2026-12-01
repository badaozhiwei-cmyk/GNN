"""
run_v7_plus_pilot.py — Isolated Stage 1 Pilot & Smoke Benchmark Runner
======================================================================
Runs controlled paired Stage 1 configs (P0..P5b) across:
  - LORO-R32 (mapped 1:1 from V6 1403 split onto HFC-2739)
  - LORO-R134a (mapped 1:1 from V6 1403 split onto HFC-2739)
  - Clean-B1 (exact 513 Fam-2 test rows + anion-disjoint train/val early stopping)

Strict protocols:
  - Zero-leakage train/val/test assertions
  - Unrounded exact physical-state aggregation before computing MAE / R2 / Bias / Violations
  - R32 pressure-bin diagnostics (P<0.2, 0.2<=P<0.6, P>=0.6 MPa)
  - Clean-B1 unseen-cation breakdown ([C7mim], [P44414], [dmim], [empy])
  - Train / Val / Test gap + Graph reliance ratio (delta_y_graph vs delta_y_desc)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
if (HERE / "processed_tri_data_hfc2739" / "meta_info.csv").is_file():
    ROOT = HERE
else:
    ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Dataset_v7_plus import (  # noqa: E402
    DecoupledTriDatasetV7Plus,
    build_clean_b1_split,
    build_exact_1403_to_2739_map,
    build_mapped_1403_loro_split,
    exact_state_keys_from_meta,
    get_v7_plus_dataloader,
)
from Model_v7_plus import IL_GAT_v7_Plus  # noqa: E402


PILOT_CONFIGS = {
    "P0_Anchor_V7A_Orig": {
        "feature_mode": "m0_9",
        "share_encoder": False,
        "emb_dim": 300,
        "enc_dims": (512, 1024, 512),
        "heads": 4,
        "concat": False,
        "norm_type": "batchnorm",
        "init_embeddings": "none",
        "inter_add_self_loops": True,
        "fusion_mode": "legacy",
        "head_mlp_dims": (1024, 512),
        "head_dropouts": (0.4, 0.3),
        "head_type": "affine",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": False,
        "weight_decay": 1e-6,
        "grad_clip": 0.0,
    },
    "P1_Shared1p26M_Mred12_Henry": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "henry",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    "P2_Shared1p26M_Mred12_Rat1P": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    "P3_Shared1p26M_Mred12_V7B_Rat1P": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.15,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    "P4_Shared1p26M_Thermo5_Rat1P": {
        "feature_mode": "thermo5",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 0,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    "P5_UltraSlim429k_Mred12_Rat1P": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": True,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    "P5b_ResPhysics_Mred12_Rat1P": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": True,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "res_physics",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    },
    # ---- Stage 1.5 / Stage 2B Finals (F0..F4): Stabilized LR + Warmup + Min-Epoch + ModDrop Sweep ----
    "F0_Shared1p26M_Rat1P_LR5e4_MD00": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.0,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    "F1_Shared1p26M_Rat1P_LR5e4_MD15": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.15,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    "F2_Shared1p26M_Rat1P_LR5e4_MD30": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.30,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    "F3_Shared1p26M_Rat1P_LR5e4_MD40": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.40,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    "F4_Slim429k_Rat1P_LR5e4_MD25": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": True,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.25,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    # ---- Healthy Graph Fix (SiLU + LayerNorm + Residual in _MolGATStack) ----
    "F1Fix_Shared1p26M_SiLULNRes_MD15": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": False,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "mol_act": "silu",
        "mol_norm": "layernorm",
        "mol_residual": True,
        "inter_act": "silu",
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.15,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
    "F4Fix_Slim429k_SiLULNRes_MD25": {
        "feature_mode": "mreduced_12",
        "share_encoder": True,
        "emb_dim": 128,
        "enc_dims": (128, 256, 128),
        "heads": 4,
        "concat": True,
        "norm_type": "layernorm",
        "init_embeddings": "xavier",
        "inter_add_self_loops": False,
        "mol_act": "silu",
        "mol_norm": "layernorm",
        "mol_residual": True,
        "inter_act": "silu",
        "fusion_mode": "balanced",
        "fusion_graph_dim": 64,
        "fusion_state_dim": 32,
        "fusion_desc_dim": 32,
        "head_mlp_dims": (256, 128),
        "head_dropouts": (0.2, 0.1),
        "head_type": "rational_1p",
        "desc_dropout_p": 0.25,
        "inverted_moddrop": True,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "lr": 5e-4,
        "warmup_epochs": 3,
        "min_epoch": 10,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_state_aggregated_metrics(df_rows: pd.DataFrame) -> dict[str, float]:
    """Aggregate by unrounded exact physical state (cation, anion, refrigerant, T_K, P_MPa)."""
    grp_cols = ["cation", "anion", "refrigerant", "T_K", "P_MPa"]
    st_df = df_rows.groupby(grp_cols, as_index=False, sort=False).agg(
        y_true=("y_true", "mean"),
        y_pred_raw=("y_pred_raw", "mean"),
    )
    y = st_df["y_true"].to_numpy(dtype=np.float64)
    p_raw = st_df["y_pred_raw"].to_numpy(dtype=np.float64)
    p_clip = np.clip(p_raw, 0.0, 1.0)

    def _safe_r2(yt, yp):
        return float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 1e-12 else float("nan")

    return {
        "n_rows": int(len(df_rows)),
        "n_states": int(len(st_df)),
        "mae_raw": float(mean_absolute_error(y, p_raw)),
        "rmse_raw": float(np.sqrt(mean_squared_error(y, p_raw))),
        "r2_raw": _safe_r2(y, p_raw),
        "bias_raw": float(np.mean(p_raw - y)),
        "mae_clip": float(mean_absolute_error(y, p_clip)),
        "rmse_clip": float(np.sqrt(mean_squared_error(y, p_clip))),
        "r2_clip": _safe_r2(y, p_clip),
        "viol_lt0": int(np.sum(p_raw < 0.0)),
        "viol_gt1": int(np.sum(p_raw > 1.0)),
        "max_pred": float(np.max(p_raw)),
    }


def compute_task_diagnostics(task_name: str, pred_df: pd.DataFrame, meta_train_cats: set[str]) -> dict:
    diag = {}
    if task_name == "LORO-R32":
        bins = [
            ("low_P_lt_0.2", pred_df["P_MPa"] < 0.2),
            ("mid_P_0.2_0.6", (pred_df["P_MPa"] >= 0.2) & (pred_df["P_MPa"] < 0.6)),
            ("high_P_ge_0.6", pred_df["P_MPa"] >= 0.6),
        ]
        for bname, mask in bins:
            sub = pred_df[mask]
            if len(sub) > 0:
                m = compute_state_aggregated_metrics(sub)
                diag[f"{bname}_mae_raw"] = m["mae_raw"]
                diag[f"{bname}_bias_raw"] = m["bias_raw"]
                diag[f"{bname}_viol_gt1"] = m["viol_gt1"]
    elif task_name == "Clean-B1":
        unseen_mask = ~pred_df["cation"].astype(str).isin(meta_train_cats)
        sub_u = pred_df[unseen_mask]
        sub_s = pred_df[~unseen_mask]
        if len(sub_u) > 0:
            mu = compute_state_aggregated_metrics(sub_u)
            diag["unseen_cat_n_states"] = mu["n_states"]
            diag["unseen_cat_mae_raw"] = mu["mae_raw"]
            diag["unseen_cat_r2_raw"] = mu["r2_raw"]
        if len(sub_s) > 0:
            ms = compute_state_aggregated_metrics(sub_s)
            diag["seen_cat_mae_raw"] = ms["mae_raw"]
    return diag


def evaluate_with_reliance(model: IL_GAT_v7_Plus, loader, criterion, device, meta_slice: pd.DataFrame, compute_reliance: bool = True):
    model.eval()
    total_loss = 0.0
    n_total = 0
    preds, targets = [], []
    dy_graph, dy_graph_shuf, dy_desc = [], [], []

    with torch.no_grad():
        for batch in loader:
            for k in ("cat", "ani", "ref"):
                batch[k] = batch[k].to(device)
            for k in ("state", "desc", "p_raw", "pr_raw", "label"):
                batch[k] = batch[k].to(device)

            out = model(batch)
            loss = criterion(out, batch["label"])
            bs = batch["label"].size(0)
            total_loss += float(loss.item()) * bs
            n_total += bs
            preds.append(out.cpu().numpy())
            targets.append(batch["label"].cpu().numpy())

            if compute_reliance:
                out_ng = model(batch, override_zero_graph=True)
                dy_graph.append(torch.abs(out - out_ng).cpu().numpy())
                if bs > 1:
                    out_sg = model(batch, override_shuffle_graph=True)
                    dy_graph_shuf.append(torch.abs(out - out_sg).cpu().numpy())
                if model.desc_dim > 0:
                    out_nd = model(batch, override_mask_desc=0.0)
                    dy_desc.append(torch.abs(out - out_nd).cpu().numpy())

    pred_arr = np.concatenate(preds).reshape(-1)
    true_arr = np.concatenate(targets).reshape(-1)
    out_df = meta_slice[["sample_id", "cation", "anion", "refrigerant", "T_K", "P_MPa", "x1"]].copy().reset_index(drop=True)
    out_df["y_true"] = true_arr
    out_df["y_pred_raw"] = pred_arr
    out_df["y_pred_clip"] = np.clip(pred_arr, 0.0, 1.0)
    out_df["abs_error_raw"] = np.abs(true_arr - pred_arr)
    out_df["abs_error_clip"] = np.abs(true_arr - out_df["y_pred_clip"].to_numpy())

    metrics = compute_state_aggregated_metrics(out_df)
    metrics["loss"] = total_loss / max(n_total, 1)

    if compute_reliance and dy_graph:
        g_arr = np.concatenate(dy_graph).reshape(-1)
        metrics["dy_graph_mean"] = float(np.mean(g_arr))
        metrics["dy_graph_median"] = float(np.median(g_arr))
        s_mean = float(np.mean(np.concatenate(dy_graph_shuf))) if dy_graph_shuf else 0.0
        metrics["dy_graph_shuffle_mean"] = s_mean
        if dy_desc:
            d_arr = np.concatenate(dy_desc).reshape(-1)
            metrics["dy_desc_mean"] = float(np.mean(d_arr))
            metrics["graph_reliance_ratio"] = float(metrics["dy_graph_mean"] / (metrics["dy_graph_mean"] + metrics["dy_desc_mean"] + 1e-12))
            metrics["true_graph_reliance_ratio"] = float(s_mean / (s_mean + metrics["dy_desc_mean"] + 1e-12))
        else:
            metrics["dy_desc_mean"] = 0.0
            metrics["graph_reliance_ratio"] = 1.0
            metrics["true_graph_reliance_ratio"] = 1.0
    return metrics, out_df


def run_single(
    task_name: str,
    cfg_name: str,
    cfg: dict,
    seed: int,
    split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_data: np.ndarray,
    raw_label: np.ndarray,
    meta_2739: pd.DataFrame,
    mol_cache: dict,
    args,
    out_base: Path,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    tr_idx, va_idx, te_idx = split_indices

    run_dir = out_base / task_name / f"{cfg_name}_seed{seed}"
    manifest_path = run_dir / "manifest.json"
    if getattr(args, "resume", False) and manifest_path.is_file() and (run_dir / "test_predictions.csv").is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"  [RESUME] Skipping completed {task_name} | {cfg_name} | seed={seed} (test_mae_raw={cached.get('test_mae_raw')})")
        return cached
    run_dir.mkdir(parents=True, exist_ok=True)

    fmode = cfg["feature_mode"]
    ds_tr = DecoupledTriDatasetV7Plus(raw_data, raw_label, tr_idx, feature_mode=fmode, mol_cache=mol_cache)
    scalers = ds_tr.fit_scalers(save_path=run_dir / "scalers.pkl")
    ds_va = DecoupledTriDatasetV7Plus(raw_data, raw_label, va_idx, feature_mode=fmode, mol_cache=mol_cache)
    ds_va.apply_scalers(scalers)
    ds_te = DecoupledTriDatasetV7Plus(raw_data, raw_label, te_idx, feature_mode=fmode, mol_cache=mol_cache)
    ds_te.apply_scalers(scalers)

    drop_last_tr = cfg["norm_type"] == "batchnorm"
    tr_loader = get_v7_plus_dataloader(ds_tr, batch_size=args.batch_size, shuffle=True, drop_last=drop_last_tr)
    va_loader = get_v7_plus_dataloader(ds_va, batch_size=args.batch_size, shuffle=False)
    te_loader = get_v7_plus_dataloader(ds_te, batch_size=args.batch_size, shuffle=False)

    model_args = {**cfg, "state_dim": ds_tr.state_dim, "desc_dim": ds_tr.desc_dim, "dropout_rate": 0.2}
    model = IL_GAT_v7_Plus(model_args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    eff_lr = float(cfg.get("lr", args.lr))
    eff_warmup = int(cfg.get("warmup_epochs", getattr(args, "warmup_epochs", 0)))
    eff_min_ep = int(cfg.get("min_epoch", getattr(args, "min_epoch", 0)))
    eff_min_ep = min(max(eff_min_ep, 0), args.epoch)
    eff_warmup = min(max(eff_warmup, 0), max(0, args.epoch - 1))

    optimizer = torch.optim.Adam(model.parameters(), lr=eff_lr, weight_decay=cfg["weight_decay"])
    if eff_warmup > 0:
        warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=eff_warmup)
        cosine_sched = CosineAnnealingLR(optimizer, T_max=max(1, args.epoch - eff_warmup), eta_min=1e-5)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[eff_warmup])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-5)
    criterion = nn.HuberLoss(delta=0.05)

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_weights = None
    best_epoch = 0
    fallback_val_loss = float("inf")
    fallback_train_loss = float("inf")
    fallback_weights = None
    fallback_epoch = 0
    patience_counter = 0
    t_start = time.time()

    meta_va = meta_2739.iloc[va_idx].reset_index(drop=True)
    meta_te = meta_2739.iloc[te_idx].reset_index(drop=True)

    for ep in range(1, args.epoch + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for batch in tr_loader:
            for k in ("cat", "ani", "ref"):
                batch[k] = batch[k].to(device)
            for k in ("state", "desc", "p_raw", "pr_raw", "label"):
                batch[k] = batch[k].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            loss = criterion(out, batch["label"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite train loss in {task_name}/{cfg_name}/seed{seed} ep {ep}")
            loss.backward()
            if cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            bs = batch["label"].size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_m, _ = evaluate_with_reliance(model, va_loader, criterion, device, meta_va, compute_reliance=False)
        val_loss = val_m["loss"]

        if np.isfinite(val_loss) and val_loss < fallback_val_loss:
            fallback_val_loss = val_loss
            fallback_train_loss = tr_loss
            fallback_epoch = ep
            fallback_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep >= eff_min_ep:
            if np.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_train_loss = tr_loss
                best_epoch = ep
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

        if ep == 1 or ep % 10 == 0 or (ep >= eff_min_ep and patience_counter >= args.patience) or ep == args.epoch:
            elapsed = time.time() - t_start
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  [{task_name} | {cfg_name} | s{seed}] ep={ep:03d}/{args.epoch} ({elapsed:.1f}s) "
                f"lr={cur_lr:.2e} tr_loss={tr_loss:.5f} val_loss={val_loss:.5f} val_MAE={val_m['mae_raw']:.4f}"
            )
        if ep >= eff_min_ep and patience_counter >= args.patience:
            break

    total_sec = time.time() - t_start
    if best_weights is None:
        best_weights = fallback_weights
        best_val_loss = fallback_val_loss
        best_train_loss = fallback_train_loss
        best_epoch = fallback_epoch
    if best_weights is None:
        raise RuntimeError(f"No valid checkpoint for {task_name}/{cfg_name}/seed{seed}")

    torch.save(best_weights, run_dir / "best_model.pth")
    model.load_state_dict(best_weights)

    val_best_m, _ = evaluate_with_reliance(model, va_loader, criterion, device, meta_va, compute_reliance=False)
    te_m, te_df = evaluate_with_reliance(model, te_loader, criterion, device, meta_te, compute_reliance=True)
    te_df.to_csv(run_dir / "test_predictions.csv", index=False)

    train_cats = set(meta_2739.iloc[tr_idx]["cation"].astype(str))
    extra_diag = compute_task_diagnostics(task_name, te_df, train_cats)

    rec = {
        "task": task_name,
        "config": cfg_name,
        "seed": seed,
        "n_params": n_params,
        "feature_mode": fmode,
        "head_type": cfg["head_type"],
        "best_epoch": best_epoch,
        "epochs_run": ep,
        "sec_total": round(total_sec, 2),
        "sec_per_epoch": round(total_sec / max(ep, 1), 3),
        "train_loss_at_best": round(best_train_loss, 6),
        "val_loss_best": round(best_val_loss, 6),
        "val_mae_raw": round(val_best_m["mae_raw"], 5),
        "train_val_loss_gap": round(best_val_loss - best_train_loss, 6),
        "test_mae_raw": round(te_m["mae_raw"], 5),
        "test_r2_raw": round(te_m["r2_raw"], 5),
        "test_mae_clip": round(te_m["mae_clip"], 5),
        "test_r2_clip": round(te_m["r2_clip"], 5),
        "test_bias_raw": round(te_m["bias_raw"], 5),
        "viol_lt0": te_m["viol_lt0"],
        "viol_gt1": te_m["viol_gt1"],
        "max_pred": round(te_m["max_pred"], 4),
        "dy_graph_mean": round(te_m.get("dy_graph_mean", 0.0), 5),
        "dy_graph_shuffle_mean": round(te_m.get("dy_graph_shuffle_mean", 0.0), 5),
        "dy_desc_mean": round(te_m.get("dy_desc_mean", 0.0), 5),
        "graph_reliance_ratio": round(te_m.get("graph_reliance_ratio", 0.0), 4),
        "true_graph_reliance_ratio": round(te_m.get("true_graph_reliance_ratio", 0.0), 4),
        **extra_diag,
    }
    if model.res_alpha is not None:
        rec["learned_res_alpha"] = round(float(model.res_alpha.detach().cpu().item()), 5)

    (run_dir / "manifest.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def main():
    parser = argparse.ArgumentParser(description="Stage 1 V7-Plus Isolated Pilot Runner")
    parser.add_argument("--tasks", type=str, default="LORO-R32,LORO-R134a,Clean-B1")
    parser.add_argument(
        "--configs",
        type=str,
        default=",".join(PILOT_CONFIGS.keys()),
    )
    parser.add_argument("--seeds", type=str, default="42,43")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_epochs", type=int, default=0)
    parser.add_argument("--min_epoch", type=int, default=0)
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true", help="Skip already completed task/config/seed manifests")
    parser.add_argument("--output_dir", type=str, default="v7_plus_experiment/pilot_results")
    args = parser.parse_args()

    if not torch.cuda.is_available() or args.device == "cpu":
        torch.set_num_threads(args.num_threads)

    hfc_dir = ROOT / "processed_tri_data_hfc2739"
    raw_data = np.load(hfc_dir / "data.npy", allow_pickle=True)
    raw_label = np.load(hfc_dir / "label.npy", allow_pickle=True)
    meta_2739 = pd.read_csv(hfc_dir / "meta_info.csv")

    map_json = HERE / "v6_1403_to_2739_mapping.json"
    v6_dir = ROOT / "processed_tri_data_v6_2x2"
    if (v6_dir / "meta_info.csv").is_file() and (v6_dir / "label.npy").is_file():
        meta_1403 = pd.read_csv(v6_dir / "meta_info.csv")
        lbl_1403 = np.load(v6_dir / "label.npy", allow_pickle=True)
        mapped_1403 = build_exact_1403_to_2739_map(meta_1403, meta_2739, lbl_1403, raw_label)
        if map_json.is_file():
            frozen_map = json.loads(map_json.read_text(encoding="utf-8"))
            assert frozen_map["mapped_indices"] == mapped_1403.tolist(), "Frozen 1403->2739 JSON disagrees with meta_info!"
    elif map_json.is_file():
        frozen_map = json.loads(map_json.read_text(encoding="utf-8"))
        mapped_1403 = np.asarray(frozen_map["mapped_indices"], dtype=np.int64)
        assert len(mapped_1403) == 1403 and len(set(mapped_1403.tolist())) == 1403
        # Verify frozen refrigerant list aligns 1:1 with meta_2739 rows
        assert meta_2739.iloc[mapped_1403]["refrigerant"].astype(str).tolist() == frozen_map["refrigerants"], (
            "1403->2739 mapping verification against meta_2739 failed!"
        )
    else:
        raise FileNotFoundError(
            "Neither processed_tri_data_v6_2x2 nor v6_1403_to_2739_mapping.json found!"
        )

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    splits_map = {}
    for t in task_list:
        if t.startswith("LORO-"):
            ref = t.replace("LORO-", "")
            splits_map[t] = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
        elif t == "Clean-B1":
            splits_map[t] = build_clean_b1_split(ROOT, meta_2739)
        else:
            raise ValueError(f"Unknown task '{t}'")

    cfg_list = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_arg = Path(args.output_dir)
    out_base = out_arg if out_arg.is_absolute() else ROOT / out_arg
    out_base.mkdir(parents=True, exist_ok=True)

    mol_cache: dict = {}
    records = []
    for t in task_list:
        print(f"\n==================== TASK: {t} (tr={len(splits_map[t][0])}, va={len(splits_map[t][1])}, te={len(splits_map[t][2])}) ====================")
        for cfg_name in cfg_list:
            cfg = PILOT_CONFIGS[cfg_name]
            for seed in seeds:
                rec = run_single(
                    t, cfg_name, cfg, seed, splits_map[t], raw_data, raw_label, meta_2739, mol_cache, args, out_base
                )
                records.append(rec)
                pd.DataFrame(records).to_csv(out_base / "pilot_runs_raw.csv", index=False)

    df = pd.DataFrame(records)
    df.to_csv(out_base / "pilot_runs_raw.csv", index=False)
    generate_pilot_summary(df, out_base)
    print(f"\nSaved raw pilot table to {out_base / 'pilot_runs_raw.csv'}")


def generate_pilot_summary(df: pd.DataFrame, out_base: Path) -> None:
    """Aggregate seed mean +/- sd and per-task diagnostics into CSV and Markdown."""
    if df.empty:
        return
    metric_cols = [
        c for c in [
            "test_mae_raw", "test_r2_raw", "test_mae_clip", "test_r2_clip",
            "test_bias_raw", "val_mae_raw", "train_val_loss_gap", "best_epoch",
            "viol_lt0", "viol_gt1", "graph_reliance_ratio", "dy_graph_mean", "dy_desc_mean",
            "low_P_lt_0.2_mae_raw", "mid_P_0.2_0.6_mae_raw", "high_P_ge_0.6_mae_raw",
            "high_P_ge_0.6_bias_raw", "high_P_ge_0.6_viol_gt1",
            "unseen_cat_mae_raw", "unseen_cat_r2_raw", "seen_cat_mae_raw",
            "learned_res_alpha", "sec_total",
        ] if c in df.columns
    ]
    rows = []
    for (task, config), grp in df.groupby(["task", "config"], sort=False):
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
        rows.append(r)

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(out_base / "pilot_summary_mean_sd.csv", index=False)

    md_lines = ["# V7-Plus Pilot / Finals Summary (Mean across Seeds)\n"]
    for task, tdf in sum_df.groupby("task", sort=False):
        md_lines.append(f"## {task}\n")
        cols = [
            "config", "n_params", "test_mae_raw_mean", "test_mae_raw_std", "test_r2_raw_mean",
            "best_epoch_min", "viol_lt0_mean", "viol_gt1_mean",
            "train_val_loss_gap_mean", "graph_reliance_ratio_mean",
        ]
        if task == "LORO-R32":
            cols += ["low_P_lt_0.2_mae_raw_mean", "high_P_ge_0.6_mae_raw_mean"]
        elif task == "Clean-B1":
            cols += ["unseen_cat_mae_raw_mean", "seen_cat_mae_raw_mean"]
        avail = [c for c in cols if c in tdf.columns]
        md_lines.append("```text\n" + tdf[avail].to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n")
    (out_base / "pilot_decision_report.md").write_text("\n".join(md_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
