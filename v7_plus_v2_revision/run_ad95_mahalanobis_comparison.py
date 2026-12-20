"""
run_ad95_mahalanobis_comparison.py — Zero-Retrain AD95 Distance Audit (P1 Fix)
==============================================================================
Compares three distance definitions in the EXACT same 128-dim F4 sys_proj latent space:
  1. Standardized RMS Euclidean (diagonal variance only — the exact metric in run_v7_plus_thermo_ad_cycle_f.py)
  2. Ledoit-Wolf Shrinkage Mahalanobis (full regularized covariance inverse Sigma_LW^-1)
  3. Ridge-Regularized Mahalanobis (Sigma + 0.05 * I)^-1
Also evaluates AD90 / AD95 / AD99 training quantiles, covariance matrix effective rank /
condition number, inside-vs-outside MAE, and AUROC for detecting top-25% high-error samples.
Writes strictly to v7_plus_v2_revision/stage1_outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V7_DIR = ROOT / "v7_plus_experiment"
OUT_DIR = HERE / "stage1_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V7_DIR))

from Dataset_v7_plus import DecoupledTriDatasetV7Plus, build_all_hfc_split, build_clean_c1_split, get_v7_plus_dataloader  # noqa: E402
from Model_v7_plus import IL_GAT_v7_Plus  # noqa: E402
from run_v7_plus_clean_c1_and_xai import PILOT_CONFIGS  # noqa: E402


def _extract_latents_and_errors(model, scalers, raw_data, raw_label, idx_arr, feature_mode: str):
    ds = DecoupledTriDatasetV7Plus(raw_data, raw_label, idx_arr, feature_mode=feature_mode)
    ds.apply_scalers(scalers)
    loader = get_v7_plus_dataloader(ds, batch_size=64, shuffle=False)

    zs, preds, trues = [], [], []
    hook_buf = []

    def _hook(_mod, _inp, out):
        hook_buf.append(out.detach().cpu().numpy())

    h = model.sys_proj.register_forward_hook(_hook)
    with torch.no_grad():
        for b in loader:
            pred = model(b)
            zs.append(hook_buf.pop())
            preds.append(pred.view(-1).cpu().numpy())
            trues.append(b["label"].view(-1).cpu().numpy())
    h.remove()
    z = np.vstack(zs).astype(np.float64)
    err = np.abs(np.concatenate(preds) - np.concatenate(trues)).astype(np.float64)
    return z, err


def main() -> None:
    cfg_name = "F4_Slim429k_Rat1P_LR5e4_MD25"
    cfg = PILOT_CONFIGS[cfg_name]
    ckpt_dir = V7_DIR / "clean_c1_xai_results" / "Clean-C1" / f"{cfg_name}_seed42"
    scalers = joblib.load(str(ckpt_dir / "scalers.pkl"))
    model = IL_GAT_v7_Plus({**cfg, "state_dim": 5, "desc_dim": 7, "dropout_rate": 0.2})
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pth", map_location="cpu"))
    model.eval()

    full_dir = ROOT / "datasets" / "full_4444_v7"
    raw_4444 = np.load(full_dir / "data.npy", allow_pickle=True)
    lbl_4444 = np.load(full_dir / "label.npy", allow_pickle=True)
    meta_4444 = pd.read_csv(full_dir / "meta_info.csv")

    hfc_dir = ROOT / "processed_tri_data_hfc2739"
    raw_2739 = np.load(hfc_dir / "data.npy", allow_pickle=True)
    lbl_2739 = np.load(hfc_dir / "label.npy", allow_pickle=True)
    meta_2739 = pd.read_csv(hfc_dir / "meta_info.csv")

    tr_c1, _, te_c1 = build_clean_c1_split(meta_2739, seed=42)
    _, _, hfo_idx, s2_idx = build_all_hfc_split(meta_4444, seed=42)
    s2_refs = meta_4444.iloc[s2_idx]["refrigerant"].astype(str).to_numpy()
    s2_ga = s2_idx[s2_refs != "R22B1"]
    s2_gb = s2_idx[s2_refs == "R22B1"]

    domains = {
        "HFC Train (13 Cations)": _extract_latents_and_errors(model, scalers, raw_2739, lbl_2739, tr_c1, cfg["feature_mode"]),
        "Clean-C1 (Phosphonium)": _extract_latents_and_errors(model, scalers, raw_2739, lbl_2739, te_c1, cfg["feature_mode"]),
        "Stage2-599 Group A": _extract_latents_and_errors(model, scalers, raw_4444, lbl_4444, s2_ga, cfg["feature_mode"]),
        "Stage2-599 Group B (R22B1)": _extract_latents_and_errors(model, scalers, raw_4444, lbl_4444, s2_gb, cfg["feature_mode"]),
        "HFO-1106 (C=C Alkenes)": _extract_latents_and_errors(model, scalers, raw_4444, lbl_4444, hfo_idx, cfg["feature_mode"]),
    }

    z_tr, _ = domains["HFC Train (13 Cations)"]
    mu = np.mean(z_tr, axis=0, keepdims=True)
    sd = np.maximum(np.std(z_tr, axis=0, keepdims=True), 1e-4)
    z_tr_std = (z_tr - mu) / sd

    # Raw covariance diagnostics
    cov_raw = np.cov(z_tr_std, rowvar=False)
    eigs = np.linalg.eigvalsh(cov_raw)
    rank = int(np.sum(eigs > 1e-6))
    cond_raw = float(np.max(eigs) / max(np.min(eigs), 1e-12))
    print(f"Train Latent z_tr shape={z_tr.shape} | Raw cov rank(>1e-6)={rank}/{z_tr.shape[1]} | cond={cond_raw:.3e} | min_eig={np.min(eigs):.3e}")

    # 1. Standardized RMS Euclidean (legacy)
    def d_rms_euc(z):
        zn = (z - mu) / sd
        return np.sqrt(np.mean(zn ** 2, axis=1))

    # 2. Ledoit-Wolf shrinkage Mahalanobis
    lw = LedoitWolf().fit(z_tr_std)
    prec_lw = lw.precision_
    print(f"Ledoit-Wolf shrinkage alpha={lw.shrinkage_:.4f}")

    def d_mahal_lw(z):
        zn = (z - mu) / sd
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", zn, prec_lw, zn), 0.0))

    # 3. Ridge-regularized Mahalanobis (lambda = 0.05)
    prec_ridge = np.linalg.inv(cov_raw + 0.05 * np.eye(z_tr_std.shape[1]))

    def d_mahal_ridge(z):
        zn = (z - mu) / sd
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", zn, prec_ridge, zn), 0.0))

    rows = []
    for m_name, fn in [
        ("Std_RMS_Euclidean", d_rms_euc),
        ("Mahalanobis_LedoitWolf", d_mahal_lw),
        ("Mahalanobis_Ridge0.05", d_mahal_ridge),
    ]:
        d_tr = fn(z_tr)
        th90, th95, th99 = [float(np.percentile(d_tr, q)) for q in (90, 95, 99)]
        for dom_name, (z, err) in domains.items():
            d = fn(z)
            in95 = d <= th95
            y_hi = (err >= np.percentile(err, 75)).astype(int)
            auc = float(roc_auc_score(y_hi, d)) if len(np.unique(y_hi)) == 2 else float("nan")
            rows.append({
                "metric": m_name,
                "domain": dom_name,
                "n_samples": int(len(z)),
                "AD90_thr": th90,
                "AD95_thr": th95,
                "AD99_thr": th99,
                "D_mean": float(np.mean(d)),
                "D_p95": float(np.percentile(d, 95)),
                "inside_AD95_pct": float(100.0 * np.mean(in95)),
                "inside_AD99_pct": float(100.0 * np.mean(d <= th99)),
                "MAE_all": float(np.mean(err)),
                "MAE_inside_AD95": float(np.mean(err[in95])) if np.any(in95) else np.nan,
                "MAE_outside_AD95": float(np.mean(err[~in95])) if np.any(~in95) else np.nan,
                "AUROC_top25_err": auc,
            })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "table_v2_ad95_euclidean_vs_mahalanobis.csv"
    out_df.to_csv(out_csv, index=False)
    print("\n=== AD95 Comparison: Standardized RMS Euclidean vs True Regularized Mahalanobis ===")
    cols = ["metric", "domain", "AD95_thr", "D_p95", "inside_AD95_pct", "MAE_inside_AD95", "MAE_outside_AD95", "AUROC_top25_err"]
    print(out_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
