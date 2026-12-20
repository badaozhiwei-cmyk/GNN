"""
run_cluster_bootstrap_revision.py — Stage 1 Zero-Retrain Cluster Bootstrap & Wilcoxon Audit
===========================================================================================
Addresses P0-5 (within-isotherm / within-IL-pair correlation in state-level Bootstrap):
  1. Preserves exact original state-level 10,000-resample Bootstrap + Wilcoxon p-value (parity check).
  2. Adds IL-pair cluster Bootstrap (cluster = cation | anion | refrigerant) + Wilcoxon on pair-mean MAE.
  3. For 12-Fold LORO, adds Refrigerant-level cluster Bootstrap (12 clusters) + Wilcoxon on ref-mean MAE.
Writes strictly to v7_plus_v2_revision/stage1_outputs/ (never overwrites frozen final_reports/).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import ExtraTreesRegressor

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V7_DIR = ROOT / "v7_plus_experiment"
OUT_DIR = HERE / "stage1_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V7_DIR))

from Dataset_v7_plus import DecoupledTriDatasetV7Plus, build_clean_c1_split  # noqa: E402

GRP_COLS = ["cation", "anion", "refrigerant", "T_K", "P_MPa"]
PAIR_COLS = ["cation", "anion", "refrigerant"]
REFS_12 = ["R125", "R134", "R134a", "R143a", "R152a", "R161", "R227ea", "R23", "R236fa", "R245fa", "R32", "R41"]
SEEDS_5 = [42, 43, 44, 45, 46]
N_BOOT = 10000


def _load_v7_loro_ens(bdir: Path, cfg: str) -> pd.DataFrame:
    seed_dfs = []
    for s in SEEDS_5:
        df = pd.concat(
            [pd.read_csv(bdir / f"LORO-{r}" / f"{cfg}_seed{s}" / "test_predictions.csv") for r in REFS_12],
            ignore_index=True,
        )
        seed_dfs.append(df)
    ens = seed_dfs[0][GRP_COLS + ["y_true"]].copy()
    ens["y_pred_raw"] = np.mean([d["y_pred_raw"].to_numpy() for d in seed_dfs], axis=0)
    st = ens.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
    st["abs_err"] = np.abs(st["y_pred_raw"] - st["y_true"])
    return st


def _load_v6_henry_loro_ens() -> pd.DataFrame:
    v6_base = ROOT / "paper_results" / "results_henry_gnn_12folds" / "results_henry_gnn_12folds"
    seed_dfs = []
    for s in SEEDS_5:
        dfs = []
        for r in REFS_12:
            d = pd.read_csv(v6_base / f"loro_{r}_preds" / f"seed{s}.csv")
            d = d.rename(columns={
                "IL cation": "cation",
                "IL anion": "anion",
                "T (K)": "T_K",
                "P (MPa)": "P_MPa",
                "true_x1": "y_true",
                "pred_x1_raw": "y_pred_raw",
            })
            dfs.append(d[GRP_COLS + ["y_true", "y_pred_raw"]])
        seed_dfs.append(pd.concat(dfs, ignore_index=True))
    ens = seed_dfs[0][GRP_COLS + ["y_true"]].copy()
    ens["y_pred_raw"] = np.mean([d["y_pred_raw"].to_numpy() for d in seed_dfs], axis=0)
    st = ens.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
    st["abs_err"] = np.abs(st["y_pred_raw"] - st["y_true"])
    return st


def _load_single_task_ens(bdir: Path, task: str, cfg: str, seeds: list[int]) -> pd.DataFrame:
    dfs = [pd.read_csv(bdir / task / f"{cfg}_seed{s}" / "test_predictions.csv") for s in seeds]
    ens = dfs[0][GRP_COLS + ["y_true"]].copy()
    ens["y_pred_raw"] = np.mean([d["y_pred_raw"].to_numpy() for d in dfs], axis=0)
    st = ens.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
    st["abs_err"] = np.abs(st["y_pred_raw"] - st["y_true"])
    return st


def _get_extratrees_clean_c1_ens() -> pd.DataFrame:
    hfc_dir = ROOT / "processed_tri_data_hfc2739"
    raw_data = np.load(hfc_dir / "data.npy", allow_pickle=True)
    raw_label = np.load(hfc_dir / "label.npy", allow_pickle=True)
    meta_2739 = pd.read_csv(hfc_dir / "meta_info.csv")

    tr_idx, va_idx, te_idx = build_clean_c1_split(meta_2739, seed=42)
    ds_tr = DecoupledTriDatasetV7Plus(raw_data, raw_label, np.concatenate([tr_idx, va_idx]), feature_mode="mreduced_12")
    ds_te = DecoupledTriDatasetV7Plus(raw_data, raw_label, te_idx, feature_mode="mreduced_12")
    x_tr = np.hstack([ds_tr.state_raw, ds_tr.desc_raw])
    y_tr = ds_tr.labels.numpy()
    x_te = np.hstack([ds_te.state_raw, ds_te.desc_raw])

    preds = []
    for s in SEEDS_5:
        reg = ExtraTreesRegressor(n_estimators=300, random_state=s, n_jobs=-1)
        reg.fit(x_tr, y_tr)
        preds.append(reg.predict(x_te))
    df = meta_2739.iloc[te_idx][GRP_COLS].copy().reset_index(drop=True)
    df["y_true"] = ds_te.labels.numpy()
    df["y_pred_raw"] = np.mean(preds, axis=0)
    st = df.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
    st["abs_err"] = np.abs(st["y_pred_raw"] - st["y_true"])
    return st


def _align_states(st_new: pd.DataFrame, st_ref: pd.DataFrame) -> pd.DataFrame:
    def _key(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["cation"] = out["cation"].astype(str).str.strip()
        out["anion"] = out["anion"].astype(str).str.strip()
        out["refrigerant"] = out["refrigerant"].astype(str).str.strip()
        out["_k"] = (
            out["cation"] + "|" + out["anion"] + "|" + out["refrigerant"]
            + "|" + out["T_K"].round(6).astype(str) + "|" + out["P_MPa"].round(6).astype(str)
        )
        return out

    a = _key(st_new)
    b = _key(st_ref)
    m = a.merge(b[["_k", "abs_err"]], on="_k", suffixes=("_new", "_ref"))
    assert len(m) == len(a) == len(b), f"Alignment mismatch: {len(m)} vs {len(a)} / {len(b)}"
    return m


def _cluster_bootstrap(
    merged: pd.DataFrame,
    cluster_col: str | None,
    seed: int = 42,
) -> dict:
    """Weighted cluster bootstrap (resampling whole clusters, preserving exact state count weighting)."""
    rng = np.random.default_rng(seed)
    e_new = merged["abs_err_new"].to_numpy(dtype=np.float64)
    e_ref = merged["abs_err_ref"].to_numpy(dtype=np.float64)
    diff = e_ref - e_new  # positive => new model has lower MAE

    if cluster_col is None:
        n = len(diff)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        b_means = np.mean(diff[idx], axis=1)
        obs_mean = float(np.mean(diff))
        ci_lo, ci_hi = np.percentile(b_means, [2.5, 97.5])
        p_wil = float(wilcoxon(e_ref, e_new, alternative="two-sided").pvalue)
        win_rate = float(100.0 * np.mean(diff > 0.0))
        return {
            "level": "state",
            "n_units": n,
            "delta_mae_ref_minus_new": obs_mean,
            "ci95_low": float(ci_lo),
            "ci95_high": float(ci_hi),
            "win_rate_pct": win_rate,
            "wilcoxon_p": p_wil,
            "significant_p05": bool(p_wil < 0.05),
            "ci_excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
        }

    grp = merged.groupby(cluster_col, sort=False)
    c_sums = grp.apply(lambda g: float(np.sum(g["abs_err_ref"] - g["abs_err_new"])), include_groups=False).to_numpy()
    c_cnts = grp.size().to_numpy(dtype=np.float64)
    c_mean_new = grp["abs_err_new"].mean().to_numpy(dtype=np.float64)
    c_mean_ref = grp["abs_err_ref"].mean().to_numpy(dtype=np.float64)
    c_diff = c_mean_ref - c_mean_new

    k = len(c_sums)
    idx = rng.integers(0, k, size=(N_BOOT, k))
    b_weighted = np.sum(c_sums[idx], axis=1) / np.sum(c_cnts[idx], axis=1)
    obs_weighted = float(np.sum(c_sums) / np.sum(c_cnts))
    ci_lo, ci_hi = np.percentile(b_weighted, [2.5, 97.5])
    if k >= 2 and np.any(c_diff != 0):
        p_wil = float(wilcoxon(c_mean_ref, c_mean_new, alternative="two-sided").pvalue)
    else:
        p_wil = float("nan")
    win_rate = float(100.0 * np.mean(c_diff > 0.0))
    return {
        "level": cluster_col,
        "n_units": k,
        "delta_mae_ref_minus_new": obs_weighted,
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "win_rate_pct": win_rate,
        "wilcoxon_p": p_wil,
        "significant_p05": bool(np.isfinite(p_wil) and p_wil < 0.05),
        "ci_excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
    }


def main() -> None:
    loro_f4 = _load_v7_loro_ens(V7_DIR / "stage2_batch2B_F4_results", "F4_Slim429k_Rat1P_LR5e4_MD25")
    loro_f0 = _load_v7_loro_ens(V7_DIR / "stage2_batch2B_F0_results", "F0_Shared1p26M_Rat1P_LR5e4_MD00")
    loro_v6h = _load_v6_henry_loro_ens()

    c1_f4 = _load_single_task_ens(V7_DIR / "clean_c1_xai_results", "Clean-C1", "F4_Slim429k_Rat1P_LR5e4_MD25", SEEDS_5)
    c1_v6h = _load_single_task_ens(V7_DIR / "clean_c1_xai_results", "Clean-C1", "V6_Henry_Mreduced", SEEDS_5)
    c1_et = _get_extratrees_clean_c1_ens()

    s2_f4 = _load_single_task_ens(V7_DIR / "stage2_batch2B_probe_results", "Stage2-599", "F4_Slim429k_Rat1P_LR5e4_MD25", SEEDS_5)
    s2_f0 = _load_single_task_ens(V7_DIR / "stage2_batch2B_probe_results", "Stage2-599", "F0_Shared1p26M_Rat1P_LR5e4_MD00", SEEDS_5)
    s2_f4fix = _load_single_task_ens(V7_DIR / "fix_verify_results", "Stage2-599", "F4Fix_Slim429k_SiLULNRes_MD25", [42, 43, 44])

    comparisons = [
        ("12-Fold LORO", "V7Plus_F4 vs V6_Henry", loro_f4, loro_v6h, True),
        ("12-Fold LORO", "V7Plus_F4 vs V7Plus_F0", loro_f4, loro_f0, True),
        ("Clean-C1 (Phosphonium)", "V7Plus_F4 vs V6_Henry", c1_f4, c1_v6h, False),
        ("Clean-C1 (Phosphonium)", "V7Plus_F4 vs ExtraTrees", c1_f4, c1_et, False),
        ("Stage2-599 (External)", "V7Plus_F4 vs V7Plus_F0", s2_f4, s2_f0, False),
        ("Stage2-599 (External)", "V7Plus_F4Fix vs V7Plus_F4", s2_f4fix, s2_f4, False),
    ]

    rows = []
    for dom, cmp_name, df_new, df_ref, add_ref_cluster in comparisons:
        m = _align_states(df_new, df_ref)
        m["pair_cluster"] = m["cation"] + "||" + m["anion"] + "||" + m["refrigerant"]
        levels = [None, "pair_cluster"] + (["refrigerant"] if add_ref_cluster else [])
        for lv in levels:
            res = _cluster_bootstrap(m, lv, seed=42)
            rows.append({
                "domain": dom,
                "comparison": cmp_name,
                "mae_new": float(m["abs_err_new"].mean()),
                "mae_ref": float(m["abs_err_ref"].mean()),
                **res,
            })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "table_v2_cluster_bootstrap_significance.csv"
    out_df.to_csv(out_csv, index=False)

    print("=== Stage 1 Cluster Bootstrap & Wilcoxon Sensitivity Audit ===")
    print(out_df.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
