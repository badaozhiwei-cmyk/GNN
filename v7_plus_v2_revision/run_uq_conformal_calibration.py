"""
run_uq_conformal_calibration.py — Zero-Retrain Split Conformal UQ Calibration (P2 Audit Fix)
============================================================================================
Evaluates 5-seed V7Plus_F4 ensemble uncertainty across all 7 domains:
  - 12-Fold LORO, Clean-B1, Clean-B2, Clean-L2, Clean-C1, Stage2-599, HFO-1106
Reports:
  1. Risk-Coverage summary: Spearman rho(sigma, |err|), Risk50, Risk80, AURC.
  2. Within-domain Split Conformal (200 repeats, 50% cal / 50% eval, state & pair-cluster splits)
     at nominal 90% coverage: constant-width SCP vs variance-scaled (5-seed sigma) SCP.
  3. Cross-domain OOD transfer check: calibrate quantile on 12-Fold LORO, evaluate coverage on
     Clean-B1/B2/L2/C1, Stage2-599, and HFO-1106 (exposing exchangeability breaks under shift).
Writes strictly to v7_plus_v2_revision/stage1_outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V7_DIR = ROOT / "v7_plus_experiment"
OUT_DIR = HERE / "stage1_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GRP_COLS = ["cation", "anion", "refrigerant", "T_K", "P_MPa"]
REFS_12 = ["R125", "R134", "R134a", "R143a", "R152a", "R161", "R227ea", "R23", "R236fa", "R245fa", "R32", "R41"]
SEEDS_5 = [42, 43, 44, 45, 46]
CFG_F4 = "F4_Slim429k_Rat1P_LR5e4_MD25"


def _load_domain_seed_stats(bdir: Path, tasks: list[str]) -> pd.DataFrame:
    seed_dfs = []
    for s in SEEDS_5:
        df = pd.concat(
            [pd.read_csv(bdir / t / f"{CFG_F4}_seed{s}" / "test_predictions.csv") for t in tasks],
            ignore_index=True,
        )
        df = df[GRP_COLS + ["y_true", "y_pred_raw"]].copy()
        df["cation"] = df["cation"].astype(str).str.strip()
        df["anion"] = df["anion"].astype(str).str.strip()
        df["refrigerant"] = df["refrigerant"].astype(str).str.strip()
        st = df.groupby(GRP_COLS, as_index=False, sort=False).mean(numeric_only=True)
        seed_dfs.append(st.rename(columns={"y_pred_raw": f"p_{s}"}))

    merged = seed_dfs[0].copy()
    for s_df in seed_dfs[1:]:
        s_col = [c for c in s_df.columns if c.startswith("p_")][0]
        merged = merged.merge(s_df[GRP_COLS + [s_col]], on=GRP_COLS, how="inner")
    assert len(merged) == len(seed_dfs[0]), f"Seed state alignment mismatch in {tasks}"

    p_mat = merged[[f"p_{s}" for s in SEEDS_5]].to_numpy(dtype=np.float64)
    merged["y_mean"] = np.mean(p_mat, axis=1)
    merged["sigma"] = np.std(p_mat, axis=1, ddof=1)
    merged["abs_err"] = np.abs(merged["y_true"].to_numpy(dtype=np.float64) - merged["y_mean"].to_numpy(dtype=np.float64))
    merged["pair_cluster"] = merged["cation"] + "||" + merged["anion"] + "||" + merged["refrigerant"]
    return merged


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def _eval_scp_repeats(df: pd.DataFrame, alpha: float = 0.10, n_rep: int = 200, by_cluster: bool = False) -> dict:
    rng = np.random.default_rng(42)
    err = df["abs_err"].to_numpy(dtype=np.float64)
    sig = np.maximum(df["sigma"].to_numpy(dtype=np.float64), 1e-4)
    clusters = df["pair_cluster"].to_numpy()
    uniq_c = np.unique(clusters)

    cov_const, wid_const, cov_norm, wid_norm = [], [], [], []
    for _ in range(n_rep):
        if by_cluster:
            if len(uniq_c) < 4:
                return {"cov_const": np.nan, "wid_const": np.nan, "cov_norm": np.nan, "wid_norm": np.nan}
            perm_c = rng.permutation(uniq_c)
            cut = len(uniq_c) // 2
            cal_m = np.isin(clusters, perm_c[:cut])
            eva_m = ~cal_m
        else:
            perm = rng.permutation(len(df))
            cut = len(df) // 2
            cal_m = np.zeros(len(df), dtype=bool)
            cal_m[perm[:cut]] = True
            eva_m = ~cal_m

        q_c = _conformal_quantile(err[cal_m], alpha)
        cov_const.append(float(np.mean(err[eva_m] <= q_c)))
        wid_const.append(float(2.0 * q_c))

        # Variance-scaled nonconformity score: |y - y_hat| / sigma
        q_n = _conformal_quantile(err[cal_m] / sig[cal_m], alpha)
        half_w = q_n * sig[eva_m]
        cov_norm.append(float(np.mean(err[eva_m] <= half_w)))
        wid_norm.append(float(np.mean(2.0 * half_w)))

    return {
        "cov_const": float(np.mean(cov_const)),
        "wid_const": float(np.mean(wid_const)),
        "cov_norm": float(np.mean(cov_norm)),
        "wid_norm": float(np.mean(wid_norm)),
    }


def _risk_coverage(df: pd.DataFrame) -> dict:
    err = df["abs_err"].to_numpy(dtype=np.float64)
    sig = df["sigma"].to_numpy(dtype=np.float64)
    order = np.argsort(sig)  # low uncertainty first
    err_sorted = err[order]
    n = len(err_sorted)
    cum_mae = np.cumsum(err_sorted) / np.arange(1, n + 1)
    mae_all = float(np.mean(err))
    mae50 = float(cum_mae[max(0, int(0.5 * n) - 1)])
    mae80 = float(cum_mae[max(0, int(0.8 * n) - 1)])
    rho, p_rho = spearmanr(sig, err)
    return {
        "mae_all": mae_all,
        "sigma_mean": float(np.mean(sig)),
        "spearman_rho": float(rho),
        "spearman_p": float(p_rho),
        "risk50_mae": mae50,
        "risk50_reduction_pct": float(100.0 * (mae_all - mae50) / max(mae_all, 1e-12)),
        "risk80_mae": mae80,
        "aurc": float(np.mean(cum_mae)),
    }


def main() -> None:
    domains = {
        "12-Fold LORO": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_F4_results", [f"LORO-{r}" for r in REFS_12]),
        "Clean-B1": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_F4_ood_results", ["Clean-B1"]),
        "Clean-B2": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_F4_ood_results", ["Clean-B2"]),
        "Clean-L2": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_F4_ood_results", ["Clean-L2"]),
        "Clean-C1": _load_domain_seed_stats(V7_DIR / "clean_c1_xai_results", ["Clean-C1"]),
        "Stage2-599": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_probe_results", ["Stage2-599"]),
        "HFO-1106": _load_domain_seed_stats(V7_DIR / "stage2_batch2B_probe_results", ["HFO-1106"]),
    }

    # Calibrate cross-domain reference quantile strictly on 12-Fold LORO
    loro_df = domains["12-Fold LORO"]
    q90_c_loro = _conformal_quantile(loro_df["abs_err"].to_numpy(), 0.10)
    q90_n_loro = _conformal_quantile(loro_df["abs_err"].to_numpy() / np.maximum(loro_df["sigma"].to_numpy(), 1e-4), 0.10)
    q95_n_loro = _conformal_quantile(loro_df["abs_err"].to_numpy() / np.maximum(loro_df["sigma"].to_numpy(), 1e-4), 0.05)

    rows = []
    for dname, df in domains.items():
        rc = _risk_coverage(df)
        scp_st = _eval_scp_repeats(df, alpha=0.10, n_rep=200, by_cluster=False)
        scp_cl = _eval_scp_repeats(df, alpha=0.10, n_rep=200, by_cluster=True)

        err = df["abs_err"].to_numpy()
        sig = np.maximum(df["sigma"].to_numpy(), 1e-4)
        rows.append({
            "domain": dname,
            "n_states": int(len(df)),
            "n_pairs": int(df["pair_cluster"].nunique()),
            **rc,
            "scp90_state_cov_const": scp_st["cov_const"],
            "scp90_state_wid_const": scp_st["wid_const"],
            "scp90_state_cov_sigma": scp_st["cov_norm"],
            "scp90_state_wid_sigma": scp_st["wid_norm"],
            "scp90_cluster_cov_const": scp_cl["cov_const"],
            "scp90_cluster_cov_sigma": scp_cl["cov_norm"],
            "xfer90_from_loro_cov_const": float(np.mean(err <= q90_c_loro)),
            "xfer90_from_loro_cov_sigma": float(np.mean(err <= q90_n_loro * sig)),
            "xfer95_from_loro_cov_sigma": float(np.mean(err <= q95_n_loro * sig)),
        })

    out_df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "table_v2_uq_conformal_calibration.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"LORO Calibrated Quantiles: q90_const={q90_c_loro:.4f} (width={2*q90_c_loro:.4f}) | q90_norm={q90_n_loro:.3f} | q95_norm={q95_n_loro:.3f}")
    print("\n=== UQ Conformal Calibration Summary (V7Plus_F4, Nominal 90% / 95%) ===")
    show_cols = [
        "domain", "n_states", "n_pairs", "mae_all", "spearman_rho", "risk50_reduction_pct", "aurc",
        "scp90_state_cov_sigma", "scp90_state_wid_sigma", "scp90_cluster_cov_sigma",
        "xfer90_from_loro_cov_const", "xfer90_from_loro_cov_sigma", "xfer95_from_loro_cov_sigma",
    ]
    print(out_df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {out_csv}")


if __name__ == "__main__":
    main()
