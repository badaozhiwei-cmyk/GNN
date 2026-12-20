"""
run_v2_kaggle.py — Unified Resumable Runner for V7-Plus V2 Revision (Local & Kaggle GPU)
=========================================================================================
Stages:
  pilot : Rat1P-Mono (1-param P-decoupled) vs Rat1P-Mono-n (2-param P-decoupled)
          on LORO-R32, LORO-R134a, Clean-C1, Stage2-599 x seeds 42,43,44 (24 runs)
          + automatic gate comparison vs frozen original F4.
  2a    : Selected monotonic head (--mono_cfg, default F4_Rat1P_Mono) x 5 seeds (42..46)
          across 12-Fold LORO + Clean-B1/B2/L2/C1 + All-HFC -> HFO-1106 & Stage2-599 (85 train runs)
          + full Autograd monotonicity audit (dx1/dP > 0, dx1/dT < 0) + .pth saving.
  2b    : Single-factor deconvoluted ablations on LORO-R32, LORO-R134a, Clean-C1, Clean-L2, Stage2-599
          x 5 seeds (42..46): A1_F4_MD00, A2_F4_MD15, A3_F1_MD25, B1_F4_SiLU, B2_F4_SiLULN,
          plus C1_F4_NoInterRes (3 tasks: LORO-R32, LORO-R134a, Clean-C1 x 5 seeds = 140 runs total).
          Logs dead_relu_ratio, true_graph_rel, R_share_A, R_share_A_std, head_entropy_R.
  2c    : Architecture-matched same-split external literature benchmarks (mreduced_12, train-only scaler)
          across ALL 7 domains (12-Fold LORO, Clean-B1/B2/L2/C1, All-HFC -> HFO-1106 & Stage2-599) x 5 seeds:
            - ANN_2022_Unbounded (Asensio-Delgado 2022 style MLP)
            - ANN_2022_Rat1PMono (same MLP + P-decoupled monotonic head)
            - CatBoost_2026 (Sheikhshoaei 2026 style + native SHAP on Clean-C1 & LORO-R134a)
            - ExtraTrees & RandomForest (fills missing 12-Fold LORO, Stage2-599, HFO-1106)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
if (HERE / "datasets" / "full_4444_v7" / "meta_info.csv").is_file():
    ROOT = HERE
    IN_SUBDIR = False
else:
    ROOT = HERE.parent
    IN_SUBDIR = True

# Allow importing Dataset_v7_plus either from flat bundle (HERE) or repo (ROOT/v7_plus_experiment)
for p in (str(HERE), str(ROOT / "v7_plus_experiment"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from Dataset_v7_plus import (  # noqa: E402
    DESC7_INDICES,
    FEATURE_SCHEMA,
    THERMO5_INDICES,
    DecoupledTriDatasetV7Plus,
    build_all_hfc_split,
    build_clean_b1_split,
    build_clean_b2_split,
    build_clean_c1_split,
    build_clean_l2_split,
    build_exact_1403_to_2739_map,
    build_mapped_1403_loro_split,
    get_v7_plus_dataloader,
)
from model_v7_plus_v2 import IL_GAT_v7_Plus_V2, MLP_ANN_2022  # noqa: E402

ALL_12_REFS = [
    "R125", "R134", "R134a", "R143a", "R152a", "R161",
    "R227ea", "R23", "R236fa", "R245fa", "R32", "R41",
]
LORO_1403_TASKS = [f"LORO-{r}" for r in ALL_12_REFS]
CLEAN_OOD_TASKS = ["Clean-B1", "Clean-B2", "Clean-L2", "Clean-C1"]
GRP_COLS = ["cation", "anion", "refrigerant", "T_K", "P_MPa"]
FEAT_12_IDX = THERMO5_INDICES + DESC7_INDICES
FEAT_12_NAMES = [
    "T_K", "P_MPa", "Tr", "Pr", "omega",
    "ref_charge", "ref_logp", "ani_mw", "cat_charge", "cat_tpsa", "ref_MW", "cat_MW",
]

# Frozen reference MAEs (5-seed Mean) for Pilot Gate check
FROZEN_F4_REF_MAE = {
    "LORO-R32": 0.05063,
    "LORO-R134a": 0.08273,
    "Clean-C1": 0.06267,
    "Stage2-599": 0.08272,
}

BASE_F4 = dict(
    feature_mode="mreduced_12",
    share_encoder=True,
    emb_dim=128,
    enc_dims=(128, 256, 128),
    heads=4,
    concat=True,
    norm_type="layernorm",
    init_embeddings="xavier",
    inter_add_self_loops=False,
    inter_use_residual=True,
    mol_act="relu",
    mol_norm="none",
    mol_residual=False,
    inter_act="relu",
    fusion_mode="balanced",
    fusion_graph_dim=64,
    fusion_state_dim=32,
    fusion_desc_dim=32,
    head_mlp_dims=(256, 128),
    head_dropouts=(0.2, 0.1),
    head_type="rational_1p",
    desc_dropout_p=0.25,
    inverted_moddrop=True,
    weight_decay=1e-4,
    grad_clip=1.0,
    lr=5e-4,
    warmup_epochs=3,
    min_epoch=10,
)

V2_CONFIGS = {
    # Stage 2A / Pilot — Strict P-decoupled monotonic heads
    "F4_Rat1P_Mono": {**BASE_F4, "head_type": "rational_1p_mono"},
    "F4_Rat1P_MonoN": {**BASE_F4, "head_type": "rational_1p_mono_n"},
    # Stage 2B — Single-factor deconvoluted ablations
    "A1_F4_MD00": {**BASE_F4, "desc_dropout_p": 0.00},
    "A2_F4_MD15": {**BASE_F4, "desc_dropout_p": 0.15},
    "A3_F1_MD25": {**BASE_F4, "concat": False, "desc_dropout_p": 0.25},
    "B1_F4_SiLU": {**BASE_F4, "mol_act": "silu", "inter_act": "silu"},
    "B2_F4_SiLULN": {**BASE_F4, "mol_act": "silu", "mol_norm": "layernorm", "inter_act": "silu"},
    "C1_F4_NoInterRes": {**BASE_F4, "inter_use_residual": False},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_deps(need_catboost: bool = False) -> None:
    try:
        import torch_geometric  # noqa: F401
    except ImportError:
        print("  [SETUP] Installing torch_geometric...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)
    if need_catboost:
        try:
            import catboost  # noqa: F401
        except ImportError:
            print("  [SETUP] Installing catboost...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "catboost"], check=True)


def load_1403_mapping(meta_2739: pd.DataFrame, lbl_2739: np.ndarray) -> np.ndarray:
    candidates = [HERE / "v6_1403_to_2739_mapping.json", ROOT / "v7_plus_experiment" / "v6_1403_to_2739_mapping.json"]
    for map_json in candidates:
        if map_json.is_file():
            frozen = json.loads(map_json.read_text(encoding="utf-8"))
            mapped = np.asarray(frozen["mapped_indices"], dtype=np.int64)
            assert len(mapped) == 1403 and len(set(mapped.tolist())) == 1403
            assert meta_2739.iloc[mapped]["refrigerant"].astype(str).tolist() == frozen["refrigerants"]
            return mapped
    v6_dir = ROOT / "processed_tri_data_v6_2x2"
    if (v6_dir / "meta_info.csv").is_file():
        return build_exact_1403_to_2739_map(
            pd.read_csv(v6_dir / "meta_info.csv"),
            meta_2739,
            np.load(v6_dir / "label.npy", allow_pickle=True),
            lbl_2739,
        )
    raise FileNotFoundError("Missing v6_1403_to_2739_mapping.json and processed_tri_data_v6_2x2!")


def state_metrics(df: pd.DataFrame) -> dict[str, float]:
    st = df.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
    yt = st["y_true"].to_numpy(dtype=np.float64)
    yp = st["y_pred_raw"].to_numpy(dtype=np.float64)
    yp_c = np.clip(yp, 0.0, 1.0)
    return {
        "n_states": int(len(st)),
        "mae_raw": float(mean_absolute_error(yt, yp)),
        "rmse_raw": float(math.sqrt(mean_squared_error(yt, yp))),
        "r2_raw": float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 1e-12 else float("nan"),
        "mae_clip": float(mean_absolute_error(yt, yp_c)),
        "bias_raw": float(np.mean(yp - yt)),
        "viol_lt0": int(np.sum(yp < 0.0)),
        "viol_gt1": int(np.sum(yp > 1.0)),
        "max_pred": float(np.max(yp)),
    }


def _pack_zip(out_dir: Path, zip_path: Path, include_ckpts: bool) -> int:
    count = 0
    tmp = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            if (not include_ckpts) and f.suffix == ".pth":
                continue
            zf.write(f, arcname=f.relative_to(out_dir))
            count += 1
    if tmp.is_file():
        tmp.replace(zip_path)
    kw = Path("/kaggle/working")
    if kw.is_dir() and zip_path.parent != kw:
        shutil.copy2(zip_path, kw / zip_path.name)
    return count


def _audit_autograd_monotonicity(
    model: IL_GAT_v7_Plus_V2,
    ds_te: DecoupledTriDatasetV7Plus,
    scalers: dict,
    device: torch.device,
    max_points: int = 300,
) -> dict[str, float]:
    """Check exact autograd dx1/dP > 0 and dx1/dT < 0 on test states (plus zero-pressure limit)."""
    model.eval()
    s_mean = torch.tensor(scalers["state_mean"], dtype=torch.float32, device=device)
    s_scale = torch.tensor(scalers["state_scale"], dtype=torch.float32, device=device)
    n_chk = min(len(ds_te), max_points)
    step_idx = np.linspace(0, len(ds_te) - 1, n_chk, dtype=int) if len(ds_te) > n_chk else np.arange(len(ds_te))

    from torch_geometric.data import Batch
    dp_vals, dt_vals, p0_preds = [], [], []
    for idx in step_idx:
        sample = ds_te[int(idx)]
        r_raw = ds_te.data[int(idx)]
        tc_val = max(float(r_raw[FEATURE_SCHEMA["Tc"]]), 1e-6)
        pc_val = max(float(r_raw[FEATURE_SCHEMA["Pc"]]), 1e-6)
        st0 = ds_te.state_raw[int(idx)]

        t_var = torch.tensor([float(st0[0])], dtype=torch.float32, device=device, requires_grad=True)
        p_var = torch.tensor([float(st0[1])], dtype=torch.float32, device=device, requires_grad=True)
        omega_t = torch.tensor([float(st0[4])], dtype=torch.float32, device=device)
        st_vec = torch.stack([t_var[0], p_var[0], t_var[0] / tc_val, p_var[0] / pc_val, omega_t[0]]).unsqueeze(0)
        st_sc = (st_vec - s_mean) / s_scale

        b = {
            "cat": Batch.from_data_list([sample["cat"]]).to(device),
            "ani": Batch.from_data_list([sample["ani"]]).to(device),
            "ref": Batch.from_data_list([sample["ref"]]).to(device),
            "state": st_sc,
            "desc": sample["desc"].unsqueeze(0).to(device),
            "p_raw": p_var,
        }
        pred = model(b)
        g_t, g_p = torch.autograd.grad(pred.sum(), [t_var, p_var])
        dt_vals.append(float(g_t.item()))
        dp_vals.append(float(g_p.item()))

        if len(p0_preds) < 10:
            with torch.no_grad():
                b0 = {**b, "p_raw": torch.zeros_like(p_var)}
                p0_preds.append(float(model(b0).item()))

    dp = np.asarray(dp_vals, dtype=np.float64)
    dt = np.asarray(dt_vals, dtype=np.float64)
    return {
        "mono_n_checked": int(len(dp)),
        "dx_dP_pos_pct": float(100.0 * np.mean(dp > 0.0)),
        "dx_dP_min": float(np.min(dp)),
        "dx_dT_neg_pct": float(100.0 * np.mean(dt < 0.0)),
        "dx_dT_max": float(np.max(dt)),
        "p0_abs_max": float(np.max(np.abs(p0_preds))) if p0_preds else float("nan"),
    }


def _eval_gnn_with_diagnostics(
    model: IL_GAT_v7_Plus_V2,
    loader,
    criterion: nn.Module,
    device: torch.device,
    meta_df: pd.DataFrame,
    compute_diag: bool = True,
) -> tuple[dict, pd.DataFrame]:
    model.eval()
    loss_sum, n_cnt = 0.0, 0
    preds, trues = [], []
    dy_graph_list, dy_desc_list, dy_shuffle_list = [], [], []
    zero_fracs, r_shares, entropies = [], [], []
    c_stds, a_stds, r_stds = [], [], []

    with torch.no_grad():
        for batch in loader:
            for k in ("cat", "ani", "ref", "state", "desc", "p_raw", "pr_raw", "label"):
                batch[k] = batch[k].to(device)
            out = model(batch, return_attention=compute_diag, track_stats=compute_diag).view(-1)
            y = batch["label"].view(-1)
            loss_sum += float(criterion(out, y).item()) * y.numel()
            n_cnt += y.numel()
            preds.append(out.cpu().numpy())
            trues.append(y.cpu().numpy())

            if compute_diag:
                if model._last_zero_fracs:
                    zero_fracs.extend(model._last_zero_fracs)
                if model._last_comp_stds is not None:
                    c_stds.append(model._last_comp_stds[0])
                    a_stds.append(model._last_comp_stds[1])
                    r_stds.append(model._last_comp_stds[2])
                if model._last_inter_attention is not None:
                    ei, alpha = model._last_inter_attention
                    # Average over heads -> (E,)
                    a_mean = alpha.mean(dim=-1).cpu().numpy()
                    ei_np = ei.cpu().numpy()
                    # dst % 3 == 2 means target node is Refrigerant (node 2); src % 3 == 1 is Anion (node 1), 0 is Cation
                    for dst_node in np.unique(ei_np[1]):
                        if int(dst_node) % 3 == 2:
                            m = ei_np[1] == dst_node
                            srcs = ei_np[0][m] % 3
                            ws = a_mean[m]
                            if np.any(srcs == 1):
                                r_shares.append(float(ws[srcs == 1].sum()))
                            w_safe = np.clip(ws, 1e-12, 1.0)
                            entropies.append(float(-np.sum(w_safe * np.log(w_safe))))
                out_zg = model(batch, override_zero_graph=True).view(-1)
                out_zd = model(batch, override_mask_desc=0.0).view(-1)
                dy_graph_list.append(float(torch.abs(out - out_zg).mean().item()))
                dy_desc_list.append(float(torch.abs(out - out_zd).mean().item()))
                if y.numel() > 1:
                    out_sh = model(batch, override_shuffle_graph=True).view(-1)
                    dy_shuffle_list.append(float(torch.abs(out - out_sh).mean().item()))

    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    df = meta_df[GRP_COLS].copy().reset_index(drop=True)
    df["y_true"] = yt
    df["y_pred_raw"] = yp
    df["y_pred_clip"] = np.clip(yp, 0.0, 1.0)
    m = state_metrics(df)
    m["loss"] = loss_sum / max(n_cnt, 1)

    if compute_diag:
        dg = float(np.mean(dy_graph_list)) if dy_graph_list else 0.0
        dd = float(np.mean(dy_desc_list)) if dy_desc_list else 0.0
        dsh = float(np.mean(dy_shuffle_list)) if dy_shuffle_list else 0.0
        m["dy_graph_mean"] = dg
        m["dy_desc_mean"] = dd
        m["graph_reliance_ratio"] = dg / (dg + dd + 1e-8)
        m["true_graph_rel"] = dsh / (dsh + dd + 1e-8)
        m["dead_relu_ratio"] = float(np.mean(zero_fracs)) if zero_fracs else float("nan")
        m["R_share_A_mean"] = float(np.mean(r_shares)) if r_shares else float("nan")
        m["R_share_A_std"] = float(np.std(r_shares, ddof=1)) if len(r_shares) > 1 else 0.0
        m["head_entropy_R_mean"] = float(np.mean(entropies)) if entropies else float("nan")
        m["std_hc"] = float(np.mean(c_stds)) if c_stds else float("nan")
        m["std_ha"] = float(np.mean(a_stds)) if a_stds else float("nan")
        m["std_hr"] = float(np.mean(r_stds)) if r_stds else float("nan")
    return m, df


def train_gnn_single(
    task_name: str,
    cfg_name: str,
    cfg: dict,
    seed: int,
    split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    raw_data: np.ndarray,
    raw_label: np.ndarray,
    meta_df: pd.DataFrame,
    mol_cache: dict,
    out_base: Path,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    save_ckpt: bool,
    run_mono_audit: bool,
    resume: bool,
    eval_zeroshot: list[tuple[str, np.ndarray]] | None = None,
) -> list[dict]:
    run_dir = out_base / task_name / f"{cfg_name}_seed{seed}"
    man_path = run_dir / "manifest.json"
    if resume and man_path.is_file() and (run_dir / "test_predictions.csv").is_file():
        if not eval_zeroshot or all(
            (out_base / zn / f"{cfg_name}_seed{seed}" / "manifest.json").is_file()
            for zn, _ in eval_zeroshot
        ):
            recs = [json.loads(man_path.read_text(encoding="utf-8"))]
            if eval_zeroshot:
                recs = [
                    json.loads((out_base / zn / f"{cfg_name}_seed{seed}" / "manifest.json").read_text(encoding="utf-8"))
                    for zn, _ in eval_zeroshot
                ]
            print(f"  [RESUME] Skip {task_name} | {cfg_name} | s{seed}")
            return recs

    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    tr_idx, va_idx, te_idx = split_indices

    fmode = cfg["feature_mode"]
    ds_tr = DecoupledTriDatasetV7Plus(raw_data, raw_label, tr_idx, feature_mode=fmode, mol_cache=mol_cache)
    ds_va = DecoupledTriDatasetV7Plus(raw_data, raw_label, va_idx, feature_mode=fmode, mol_cache=mol_cache)
    ds_te = DecoupledTriDatasetV7Plus(raw_data, raw_label, te_idx, feature_mode=fmode, mol_cache=mol_cache)

    scalers = ds_tr.fit_scalers(save_path=run_dir / "scalers.pkl" if save_ckpt else None)
    ds_va.apply_scalers(scalers)
    ds_te.apply_scalers(scalers)

    drop_last = (len(ds_tr) % batch_size == 1)
    tr_loader = get_v7_plus_dataloader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    va_loader = get_v7_plus_dataloader(ds_va, batch_size=batch_size, shuffle=False)
    te_loader = get_v7_plus_dataloader(ds_te, batch_size=batch_size, shuffle=False)

    model_args = {**cfg, "state_dim": ds_tr.state_dim, "desc_dim": ds_tr.desc_dim, "dropout_rate": 0.2}
    model = IL_GAT_v7_Plus_V2(model_args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    lr = float(cfg.get("lr", 5e-4))
    wd = float(cfg.get("weight_decay", 1e-4))
    warmup_ep = min(int(cfg.get("warmup_epochs", 3)), max(epochs - 1, 0))
    min_ep = min(int(cfg.get("min_epoch", 10)), epochs)
    grad_clip = float(cfg.get("grad_clip", 1.0))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if warmup_ep > 0 and epochs > warmup_ep:
        sch_w = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_ep)
        sch_c = CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_ep, 1), eta_min=1e-5)
        scheduler = SequentialLR(optimizer, schedulers=[sch_w, sch_c], milestones=[warmup_ep])
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)

    criterion = nn.HuberLoss(delta=0.05)
    best_val = float("inf")
    best_tr = float("inf")
    best_ep = 0
    best_w = None
    pat_cnt = 0
    t0 = time.time()

    meta_va = meta_df.iloc[va_idx].reset_index(drop=True)
    meta_te = meta_df.iloc[te_idx].reset_index(drop=True)

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, tr_cnt = 0.0, 0
        for batch in tr_loader:
            for k in ("cat", "ani", "ref", "state", "desc", "p_raw", "pr_raw", "label"):
                batch[k] = batch[k].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch).view(-1)
            loss = criterion(out, batch["label"].view(-1))
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            bs = batch["label"].numel()
            tr_sum += float(loss.item()) * bs
            tr_cnt += bs
        scheduler.step()
        tr_loss = tr_sum / max(tr_cnt, 1)

        va_m, _ = _eval_gnn_with_diagnostics(model, va_loader, criterion, device, meta_va, compute_diag=False)
        va_loss = va_m["loss"]
        if np.isfinite(va_loss) and (va_loss < best_val or best_w is None):
            best_val = va_loss
            best_tr = tr_loss
            best_ep = ep
            best_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pat_cnt = 0
        elif ep >= min_ep:
            pat_cnt += 1

        if ep == 1 or ep % 25 == 0 or ep == epochs or (ep >= min_ep and pat_cnt >= patience):
            print(
                f"  [{task_name} | {cfg_name} | s{seed}] ep={ep:03d}/{epochs} ({time.time()-t0:.1f}s) "
                f"tr={tr_loss:.5f} va={va_loss:.5f}"
            )
        if ep >= min_ep and pat_cnt >= patience:
            break

    sec_total = time.time() - t0
    assert best_w is not None
    model.load_state_dict(best_w)
    if save_ckpt:
        torch.save(best_w, run_dir / "best_model.pth")

    te_m, te_df = _eval_gnn_with_diagnostics(model, te_loader, criterion, device, meta_te, compute_diag=True)
    te_df.to_csv(run_dir / "test_predictions.csv", index=False)

    mono_stats = _audit_autograd_monotonicity(model, ds_te, scalers, device) if run_mono_audit else {}

    rec = {
        "task": task_name,
        "config": cfg_name,
        "seed": seed,
        "n_params": n_params,
        "head_type": cfg["head_type"],
        "best_epoch": best_ep,
        "epochs_run": ep,
        "sec_total": round(sec_total, 2),
        "train_loss_at_best": round(best_tr, 6),
        "val_loss_best": round(best_val, 6),
        "test_mae_raw": round(te_m["mae_raw"], 5),
        "test_rmse_raw": round(te_m["rmse_raw"], 5),
        "test_r2_raw": round(te_m["r2_raw"], 5),
        "test_bias_raw": round(te_m["bias_raw"], 5),
        "viol_total": te_m["viol_lt0"] + te_m["viol_gt1"],
        "max_pred": round(te_m["max_pred"], 4),
        "graph_reliance_ratio": round(te_m["graph_reliance_ratio"], 4),
        "true_graph_rel": round(te_m["true_graph_rel"], 4),
        "dead_relu_ratio": round(te_m["dead_relu_ratio"], 4),
        "R_share_A_mean": round(te_m["R_share_A_mean"], 4),
        "R_share_A_std": round(te_m["R_share_A_std"], 5),
        "head_entropy_R_mean": round(te_m["head_entropy_R_mean"], 5),
        "std_hc": round(te_m["std_hc"], 4),
        "std_ha": round(te_m["std_ha"], 4),
        "std_hr": round(te_m["std_hr"], 4),
        **mono_stats,
    }
    man_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    if not eval_zeroshot:
        return [rec]

    zs_recs = []
    for zs_name, zs_idx in eval_zeroshot:
        zs_dir = out_base / zs_name / f"{cfg_name}_seed{seed}"
        zs_dir.mkdir(parents=True, exist_ok=True)
        ds_zs = DecoupledTriDatasetV7Plus(raw_data, raw_label, zs_idx, feature_mode=fmode, mol_cache=mol_cache)
        ds_zs.apply_scalers(scalers)
        zs_loader = get_v7_plus_dataloader(ds_zs, batch_size=batch_size, shuffle=False)
        meta_zs = meta_df.iloc[zs_idx].reset_index(drop=True)
        zm, zdf = _eval_gnn_with_diagnostics(model, zs_loader, criterion, device, meta_zs, compute_diag=True)
        zdf.to_csv(zs_dir / "test_predictions.csv", index=False)
        zmono = _audit_autograd_monotonicity(model, ds_zs, scalers, device) if run_mono_audit else {}
        zrec = {
            **rec,
            "task": zs_name,
            "test_mae_raw": round(zm["mae_raw"], 5),
            "test_rmse_raw": round(zm["rmse_raw"], 5),
            "test_r2_raw": round(zm["r2_raw"], 5),
            "test_bias_raw": round(zm["bias_raw"], 5),
            "viol_total": zm["viol_lt0"] + zm["viol_gt1"],
            "max_pred": round(zm["max_pred"], 4),
            "graph_reliance_ratio": round(zm["graph_reliance_ratio"], 4),
            "true_graph_rel": round(zm["true_graph_rel"], 4),
            "dead_relu_ratio": round(zm["dead_relu_ratio"], 4),
            "R_share_A_mean": round(zm["R_share_A_mean"], 4),
            "R_share_A_std": round(zm["R_share_A_std"], 5),
            "head_entropy_R_mean": round(zm["head_entropy_R_mean"], 5),
            "std_hc": round(zm["std_hc"], 4),
            "std_ha": round(zm["std_ha"], 4),
            "std_hr": round(zm["std_hr"], 4),
            **zmono,
        }
        (zs_dir / "manifest.json").write_text(json.dumps(zrec, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [{zs_name} | {cfg_name} | s{seed}] MAE={zrec['test_mae_raw']:.4f} R2={zrec['test_r2_raw']:.4f} viol={zrec['viol_total']}")
        zs_recs.append(zrec)
    return zs_recs


def _summarize_runs(out_base: Path, recs: list[dict], prefix: str) -> pd.DataFrame:
    df_raw = pd.DataFrame(recs)
    df_raw.to_csv(out_base / f"{prefix}_runs_raw.csv", index=False)
    if df_raw.empty:
        return df_raw

    num_cols = [
        c for c in [
            "test_mae_raw", "test_rmse_raw", "test_r2_raw", "viol_total",
            "graph_reliance_ratio", "true_graph_rel", "dead_relu_ratio",
            "R_share_A_mean", "R_share_A_std", "head_entropy_R_mean",
            "dx_dP_pos_pct", "dx_dP_min", "dx_dT_neg_pct", "p0_abs_max",
        ] if c in df_raw.columns
    ]
    rows = []
    for (task, cfg), grp in df_raw.groupby(["task", "config"], sort=False):
        r = {"task": task, "config": cfg, "n_seeds": int(len(grp))}
        if "n_params" in grp.columns:
            r["n_params"] = int(grp["n_params"].iloc[0])
        for c in num_cols:
            vals = grp[c].dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                r[f"{c}_mean"] = float(np.mean(vals))
                r[f"{c}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        # Ensemble MAE/R2
        dfs = []
        for s in grp["seed"].astype(int).tolist():
            p = out_base / task / f"{cfg}_seed{s}" / "test_predictions.csv"
            if p.is_file():
                dfs.append(pd.read_csv(p))
        if dfs:
            m = dfs[0][GRP_COLS + ["y_true"]].copy()
            m["y_pred_raw"] = np.mean([d["y_pred_raw"].to_numpy() for d in dfs], axis=0)
            em = state_metrics(m)
            r["ens_mae_raw"] = em["mae_raw"]
            r["ens_r2_raw"] = em["r2_raw"]
            r["ens_viol"] = em["viol_lt0"] + em["viol_gt1"]
        rows.append(r)

    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(out_base / f"{prefix}_summary_mean_sd.csv", index=False)
    return df_sum


def _print_pilot_gate(df_sum: pd.DataFrame, out_base: Path) -> None:
    lines = ["# V7-Plus V2 Pilot Gate Report (Rat1P-Mono vs Original Frozen F4)\n"]
    lines.append("| Task | Original F4 MAE | Config | V2 Mean MAE | ΔMAE vs F4 | dx/dP > 0 % | min(dx/dP) | p=0 max | Gate (Δ ≤ +0.005) |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_sum.iterrows():
        ref = FROZEN_F4_REF_MAE.get(r["task"], float("nan"))
        delta = r["test_mae_raw_mean"] - ref
        ok = "PASS" if (delta <= 0.005 and r.get("dx_dP_pos_pct_mean", 0.0) == 100.0) else "CHECK"
        lines.append(
            f"| {r['task']} | {ref:.5f} | `{r['config']}` | {r['test_mae_raw_mean']:.5f} | {delta:+.5f} "
            f"| {r.get('dx_dP_pos_pct_mean', float('nan')):.1f}% | {r.get('dx_dP_min_mean', float('nan')):.4g} "
            f"| {r.get('p0_abs_max_mean', float('nan')):.2e} | **{ok}** |"
        )
    txt = "\n".join(lines) + "\n"
    (out_base / "pilot_gate_report.md").write_text(txt, encoding="utf-8")
    print("\n" + txt)


def _train_ann_single(
    X_tr: np.ndarray, y_tr: np.ndarray, p_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray, p_va: np.ndarray,
    X_te_list: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]],
    head_type: str,
    seed: int,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
) -> list[tuple[str, dict, pd.DataFrame]]:
    set_seed(seed)
    model = MLP_ANN_2022(in_dim=12, hidden_dims=(128, 64, 32), dropout=0.1, act_type="tanh", head_type=head_type).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.HuberLoss(delta=0.05)

    ds_tr = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(p_tr), torch.from_numpy(y_tr))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    xv = torch.from_numpy(X_va).to(device)
    pv = torch.from_numpy(p_va).to(device)
    yv = torch.from_numpy(y_va).to(device)

    best_va, best_w, pat = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, pb, yb in dl_tr:
            xb, pb, yb = xb.to(device), pb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, pb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(crit(model(xv, pv), yv).item())
        if np.isfinite(vl) and (vl < best_va or best_w is None):
            best_va, best_w, pat = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        elif ep >= 10:
            pat += 1
        if ep >= 10 and pat >= patience:
            break
    model.load_state_dict(best_w)
    model.eval()
    outs = []
    with torch.no_grad():
        for name, xt, yt, pt, meta_te in X_te_list:
            yp = model(torch.from_numpy(xt).to(device), torch.from_numpy(pt).to(device)).cpu().numpy()
            df = meta_te[GRP_COLS].copy().reset_index(drop=True)
            df["y_true"] = yt
            df["y_pred_raw"] = yp
            df["y_pred_clip"] = np.clip(yp, 0.0, 1.0)
            outs.append((name, state_metrics(df), df))
    return outs


def run_stage_2c(
    raw_4444: np.ndarray,
    lbl_4444: np.ndarray,
    meta_4444: pd.DataFrame,
    meta_2739: pd.DataFrame,
    mapped_1403: np.ndarray,
    seeds: list[int],
    out_base: Path,
    device: torch.device,
    epochs: int,
    patience: int,
    batch_size: int,
    resume: bool,
) -> pd.DataFrame:
    from catboost import CatBoostRegressor, Pool

    X_all = np.asarray([[float(r[c]) for c in FEAT_12_IDX] for r in raw_4444], dtype=np.float32)
    y_all = np.asarray(lbl_4444, dtype=np.float32).reshape(-1)
    p_all = np.asarray([float(r[FEATURE_SCHEMA["P"]]) for r in raw_4444], dtype=np.float32)

    tasks: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[str, np.ndarray]] | None]] = []
    for ref in ALL_12_REFS:
        sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
        tasks.append((f"LORO-{ref}", sp, None))
    tasks.append(("Clean-B1", build_clean_b1_split(ROOT, meta_2739), None))
    tasks.append(("Clean-B2", build_clean_b2_split(ROOT, meta_2739), None))
    tasks.append(("Clean-L2", build_clean_l2_split(ROOT, meta_2739), None))
    tasks.append(("Clean-C1", build_clean_c1_split(meta_2739), None))
    tr_h, va_h, hfo_idx, s2_idx = build_all_hfc_split(meta_4444, seed=42)
    tasks.append(("All-HFC", (tr_h, va_h, va_h), [("HFO-1106", hfo_idx), ("Stage2-599", s2_idx)]))

    recs: list[dict] = []
    shap_rows: list[dict] = []
    for tname, (tr_idx, va_idx, te_idx), zs_list in tasks:
        scaler = StandardScaler().fit(X_all[tr_idx])
        X_tr = scaler.transform(X_all[tr_idx]).astype(np.float32)
        X_va = scaler.transform(X_all[va_idx]).astype(np.float32)
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        p_tr, p_va = p_all[tr_idx], p_all[va_idx]

        eval_targets = (
            [(zn, scaler.transform(X_all[zi]).astype(np.float32), y_all[zi], p_all[zi], meta_4444.iloc[zi].reset_index(drop=True)) for zn, zi in zs_list]
            if zs_list
            else [(tname, scaler.transform(X_all[te_idx]).astype(np.float32), y_all[te_idx], p_all[te_idx], meta_4444.iloc[te_idx].reset_index(drop=True))]
        )

        # Combine train+val only for tree baselines that have no early stopping (ET / RF), matching existing repo protocol
        X_trva = np.vstack([X_tr, X_va])
        y_trva = np.concatenate([y_tr, y_va])

        for mname in ("ANN_2022_Unbounded", "ANN_2022_Rat1PMono", "CatBoost_2026", "ExtraTrees", "RandomForest"):
            for s in seeds:
                if resume and all(
                    (out_base / en / f"{mname}_seed{s}" / "manifest.json").is_file()
                    for en, *_ in eval_targets
                ):
                    for en, *_ in eval_targets:
                        recs.append(json.loads((out_base / en / f"{mname}_seed{s}" / "manifest.json").read_text(encoding="utf-8")))
                    continue

                if mname == "ANN_2022_Unbounded":
                    outs = _train_ann_single(X_tr, y_tr, p_tr, X_va, y_va, p_va, eval_targets, "affine", s, device, epochs, patience, batch_size)
                elif mname == "ANN_2022_Rat1PMono":
                    outs = _train_ann_single(X_tr, y_tr, p_tr, X_va, y_va, p_va, eval_targets, "rational_1p_mono", s, device, epochs, patience, batch_size)
                elif mname == "CatBoost_2026":
                    cb = CatBoostRegressor(
                        iterations=2000, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
                        loss_function="RMSE", random_seed=s, verbose=0,
                    )
                    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=100, verbose=False)
                    outs = []
                    for en, xt, yt, _, meta_te in eval_targets:
                        yp = cb.predict(xt)
                        df = meta_te[GRP_COLS].copy().reset_index(drop=True)
                        df["y_true"] = yt
                        df["y_pred_raw"] = yp
                        df["y_pred_clip"] = np.clip(yp, 0.0, 1.0)
                        outs.append((en, state_metrics(df), df))
                        if en in ("Clean-C1", "LORO-R134a") and s == seeds[0]:
                            sv = cb.get_feature_importance(Pool(xt, yt), type="ShapValues")[:, :-1]
                            for j, fn in enumerate(FEAT_12_NAMES):
                                shap_rows.append({
                                    "domain": en,
                                    "feature": fn,
                                    "mean_abs_shap": float(np.mean(np.abs(sv[:, j]))),
                                    "mean_signed_shap": float(np.mean(sv[:, j])),
                                })
                elif mname == "ExtraTrees":
                    reg = ExtraTreesRegressor(n_estimators=300, random_state=s, n_jobs=-1)
                    reg.fit(X_trva, y_trva)
                    outs = []
                    for en, xt, yt, _, meta_te in eval_targets:
                        yp = reg.predict(xt)
                        df = meta_te[GRP_COLS].copy().reset_index(drop=True)
                        df["y_true"] = yt
                        df["y_pred_raw"] = yp
                        df["y_pred_clip"] = np.clip(yp, 0.0, 1.0)
                        outs.append((en, state_metrics(df), df))
                else:  # RandomForest
                    reg = RandomForestRegressor(n_estimators=300, random_state=s, n_jobs=-1)
                    reg.fit(X_trva, y_trva)
                    outs = []
                    for en, xt, yt, _, meta_te in eval_targets:
                        yp = reg.predict(xt)
                        df = meta_te[GRP_COLS].copy().reset_index(drop=True)
                        df["y_true"] = yt
                        df["y_pred_raw"] = yp
                        df["y_pred_clip"] = np.clip(yp, 0.0, 1.0)
                        outs.append((en, state_metrics(df), df))

                for en, em, df_pred in outs:
                    rdir = out_base / en / f"{mname}_seed{s}"
                    rdir.mkdir(parents=True, exist_ok=True)
                    df_pred.to_csv(rdir / "test_predictions.csv", index=False)
                    rec = {
                        "task": en,
                        "config": mname,
                        "seed": s,
                        "test_mae_raw": round(em["mae_raw"], 5),
                        "test_rmse_raw": round(em["rmse_raw"], 5),
                        "test_r2_raw": round(em["r2_raw"], 5),
                        "test_bias_raw": round(em["bias_raw"], 5),
                        "viol_total": em["viol_lt0"] + em["viol_gt1"],
                        "max_pred": round(em["max_pred"], 4),
                    }
                    (rdir / "manifest.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                    recs.append(rec)
        print(f"  [2C DONE] Task={tname} ({len(seeds)} seeds x 5 baselines)")

    if shap_rows:
        pd.DataFrame(shap_rows).to_csv(out_base / "stage2c_catboost_shap_summary.csv", index=False)
    return _summarize_runs(out_base, recs, "stage2c")


def main() -> None:
    parser = argparse.ArgumentParser(description="V7-Plus V2 Unified Kaggle/Local Runner")
    parser.add_argument("--stage", choices=["pilot", "2a", "2b", "2c", "all"], default="pilot")
    parser.add_argument("--mono_cfg", choices=["F4_Rat1P_Mono", "F4_Rat1P_MonoN"], default="F4_Rat1P_Mono")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="1-epoch 1-seed fast smoke test")
    args = parser.parse_args()

    ensure_deps(need_catboost=(args.stage in ("2c", "all")))

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    resume = not args.no_resume
    epochs = 2 if args.dry_run else args.epoch
    patience = 2 if args.dry_run else args.patience

    out_base = Path(args.output_dir) if args.output_dir else (HERE / f"v2_outputs_{args.stage}")
    out_base.mkdir(parents=True, exist_ok=True)
    zip_name = f"v7_plus_v2_{args.stage}_results.zip"
    zip_path = (HERE / zip_name) if not Path("/kaggle/working").is_dir() else (Path("/kaggle/working") / zip_name)

    print("=" * 80)
    print(f"  V7-PLUS V2 REVISION RUNNER | stage={args.stage} | device={device} | dry_run={args.dry_run}")
    print(f"  ROOT={ROOT} | OUT={out_base}")
    print("=" * 80)

    hfc_dir = ROOT / "processed_tri_data_hfc2739"
    full_dir = ROOT / "datasets" / "full_4444_v7"
    raw_2739 = np.load(hfc_dir / "data.npy", allow_pickle=True)
    lbl_2739 = np.load(hfc_dir / "label.npy", allow_pickle=True)
    meta_2739 = pd.read_csv(hfc_dir / "meta_info.csv")
    raw_4444 = np.load(full_dir / "data.npy", allow_pickle=True)
    lbl_4444 = np.load(full_dir / "label.npy", allow_pickle=True)
    meta_4444 = pd.read_csv(full_dir / "meta_info.csv")
    mapped_1403 = load_1403_mapping(meta_2739, lbl_2739)
    mol_cache: dict = {}

    t_start = time.time()
    last_zip = t_start

    def maybe_checkpoint_zip(include_ckpts: bool) -> None:
        nonlocal last_zip
        if (time.time() - last_zip) >= 900:  # every 15 min
            pz = Path("/kaggle/working/v7_plus_v2_partial.zip") if Path("/kaggle/working").is_dir() else (HERE / "v7_plus_v2_partial.zip")
            n_f = _pack_zip(out_base, pz, include_ckpts=False)
            print(f"  [CHECKPOINT ZIP] Packed {n_f} lightweight files -> {pz}")
            last_zip = time.time()

    stages = ["pilot", "2a", "2b", "2c"] if args.stage == "all" else [args.stage]

    for stg in stages:
        if stg == "pilot":
            seeds = [42] if args.dry_run else ([int(x) for x in args.seeds.split(",")] if args.seeds else [42, 43, 44])
            recs = []
            hfc_sp = build_all_hfc_split(meta_4444, seed=42)
            for cname in ("F4_Rat1P_Mono", "F4_Rat1P_MonoN"):
                cfg = V2_CONFIGS[cname]
                for ref in ("R32", "R134a"):
                    sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
                    for s in seeds:
                        recs.extend(train_gnn_single(f"LORO-{ref}", cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, True, resume))
                        maybe_checkpoint_zip(False)
                sp_c1 = build_clean_c1_split(meta_2739)
                for s in seeds:
                    recs.extend(train_gnn_single("Clean-C1", cname, cfg, s, sp_c1, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, True, resume))
                    maybe_checkpoint_zip(False)
                for s in seeds:
                    recs.extend(train_gnn_single("All-HFC", cname, cfg, s, (hfc_sp[0], hfc_sp[1], hfc_sp[1]), raw_4444, lbl_4444, meta_4444, mol_cache, out_base, device, epochs, patience, args.batch_size, False, True, resume, eval_zeroshot=[("Stage2-599", hfc_sp[3])]))
                    maybe_checkpoint_zip(False)
            df_sum = _summarize_runs(out_base, recs, "pilot")
            _print_pilot_gate(df_sum, out_base)

        elif stg == "2a":
            seeds = [42] if args.dry_run else ([int(x) for x in args.seeds.split(",")] if args.seeds else [42, 43, 44, 45, 46])
            cname = args.mono_cfg
            cfg = V2_CONFIGS[cname]
            recs = []
            refs = ["R32"] if args.dry_run else ALL_12_REFS
            for ref in refs:
                sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
                for s in seeds:
                    recs.extend(train_gnn_single(f"LORO-{ref}", cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, True, True, resume))
                    maybe_checkpoint_zip(True)
            for tname, sp in (
                [("Clean-C1", build_clean_c1_split(meta_2739))]
                if args.dry_run
                else [
                    ("Clean-B1", build_clean_b1_split(ROOT, meta_2739)),
                    ("Clean-B2", build_clean_b2_split(ROOT, meta_2739)),
                    ("Clean-L2", build_clean_l2_split(ROOT, meta_2739)),
                    ("Clean-C1", build_clean_c1_split(meta_2739)),
                ]
            ):
                for s in seeds:
                    recs.extend(train_gnn_single(tname, cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, True, True, resume))
                    maybe_checkpoint_zip(True)
            hfc_sp = build_all_hfc_split(meta_4444, seed=42)
            for s in seeds:
                recs.extend(train_gnn_single("All-HFC", cname, cfg, s, (hfc_sp[0], hfc_sp[1], hfc_sp[1]), raw_4444, lbl_4444, meta_4444, mol_cache, out_base, device, epochs, patience, args.batch_size, True, True, resume, eval_zeroshot=[("HFO-1106", hfc_sp[2]), ("Stage2-599", hfc_sp[3])]))
                maybe_checkpoint_zip(True)
            _summarize_runs(out_base, recs, "stage2a")

        elif stg == "2b":
            seeds = [42] if args.dry_run else ([int(x) for x in args.seeds.split(",")] if args.seeds else [42, 43, 44, 45, 46])
            ablation_cfgs = ["A1_F4_MD00", "A2_F4_MD15", "A3_F1_MD25", "B1_F4_SiLU", "B2_F4_SiLULN"]
            recs = []
            hfc_sp = build_all_hfc_split(meta_4444, seed=42)
            for cname in (["C1_F4_NoInterRes"] if args.dry_run else ablation_cfgs):
                cfg = V2_CONFIGS[cname]
                for ref in ("R32", "R134a"):
                    sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
                    for s in seeds:
                        recs.extend(train_gnn_single(f"LORO-{ref}", cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, False, resume))
                        maybe_checkpoint_zip(False)
                for tname, sp in [("Clean-C1", build_clean_c1_split(meta_2739)), ("Clean-L2", build_clean_l2_split(ROOT, meta_2739))]:
                    for s in seeds:
                        recs.extend(train_gnn_single(tname, cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, False, resume))
                        maybe_checkpoint_zip(False)
                for s in seeds:
                    recs.extend(train_gnn_single("All-HFC", cname, cfg, s, (hfc_sp[0], hfc_sp[1], hfc_sp[1]), raw_4444, lbl_4444, meta_4444, mol_cache, out_base, device, epochs, patience, args.batch_size, False, False, resume, eval_zeroshot=[("Stage2-599", hfc_sp[3])]))
                    maybe_checkpoint_zip(False)
            if not args.dry_run:
                cname = "C1_F4_NoInterRes"
                cfg = V2_CONFIGS[cname]
                for ref in ("R32", "R134a"):
                    sp = build_mapped_1403_loro_split(ROOT, ref, meta_2739, mapped_1403)
                    for s in seeds:
                        recs.extend(train_gnn_single(f"LORO-{ref}", cname, cfg, s, sp, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, False, resume))
                        maybe_checkpoint_zip(False)
                sp_c1 = build_clean_c1_split(meta_2739)
                for s in seeds:
                    recs.extend(train_gnn_single("Clean-C1", cname, cfg, s, sp_c1, raw_2739, lbl_2739, meta_2739, mol_cache, out_base, device, epochs, patience, args.batch_size, False, False, resume))
                    maybe_checkpoint_zip(False)
            _summarize_runs(out_base, recs, "stage2b")

        elif stg == "2c":
            seeds = [42] if args.dry_run else ([int(x) for x in args.seeds.split(",")] if args.seeds else [42, 43, 44, 45, 46])
            run_stage_2c(raw_4444, lbl_4444, meta_4444, meta_2739, mapped_1403, seeds, out_base, device, epochs, patience, args.batch_size, resume)

    n_packed = _pack_zip(out_base, zip_path, include_ckpts=(args.stage in ("2a", "all") and not args.dry_run))
    print(f"\nALL DONE in {(time.time()-t_start)/60.0:.2f} min | Packed {n_packed} files -> {zip_path}")


if __name__ == "__main__":
    main()
