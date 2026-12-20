"""
run_cycle_screening_revision.py — Stage 1 Physically Consistent 391-IL Cycle Screening Tables
=============================================================================================
Addresses P0-3 (P_gen < P_abs anomaly in original run_v7_plus_thermo_ad_cycle_f.py):
  - Re-packages physically valid P_gen >= P_abs benchmarks from frozen parity CSVs:
      1. Isobaric Absorption Cycle: R134a & R32 at 0.40 MPa (25 C -> 90 C), P_gen = P_abs
      2. Pressurized Generator Stress Test: R134a (25 C, 0.35 MPa -> 74.9 C, 0.887 MPa), P_gen > P_abs
  - Labels the legacy 0.50 -> 0.20 MPa (R134a) and 0.80 -> 0.30 MPa (R32) benchmark honestly as:
      'TSA/PSA Combined Pressure-Swing Desorption Reference (P_gen < P_abs)'
  - Applies consistent Industrial Tier-1 filters (short-chain <= C4 & hydrolysis-stable, excluding [BF4]/[PF6]).
Writes strictly to v7_plus_v2_revision/stage1_outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAB_DIR = ROOT / "v7_plus_experiment" / "final_reports"
OUT_DIR = HERE / "stage1_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact same industrial filter definitions as run_v7_plus_desktop_benchmark_parity.py
SHORT_CHAIN_LOW_VISC = {
    "[P4441]", "[P4442]", "[bmim]", "[bmpy]", "[dmim]",
    "[dmpim]", "[emim]", "[empy]", "[hmim]", "[m-2-HEA]", "[pmpy]",
}
HYDROLYSIS_UNSTABLE = {"[BF4]", "[PF6]"}


def _apply_industrial_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cation"] = out["cation"].astype(str).str.strip()
    out["anion"] = out["anion"].astype(str).str.strip()
    out["rule_short_chain"] = out["cation"].isin(SHORT_CHAIN_LOW_VISC)
    out["rule_hydro_stable"] = ~out["anion"].isin(HYDROLYSIS_UNSTABLE)
    out["industrial_tier1"] = out["rule_short_chain"] & out["rule_hydro_stable"]
    return out


def main() -> None:
    summary_rows = []
    top_rows = []

    # 1. Primary valid benchmark A: Isobaric 0.40 MPa (25 C -> 90 C), P_gen = P_abs
    iso_path = TAB_DIR / "table_parity_05_isobaric_391_screening.csv"
    df_iso = pd.read_csv(iso_path)
    for ref in ("R134a", "R32"):
        sub = df_iso[df_iso["refrigerant"] == ref].copy()
        gate_pass = sub["gate_3tier_pass"].astype(bool)
        ind_pass = sub["industrial_tier1"].astype(bool) & gate_pass
        summary_rows.append({
            "benchmark": f"Isobaric_{ref}_0.40MPa",
            "cycle_type": "Standard Isobaric Thermal-Swing (P_gen = P_abs)",
            "conditions": "298.15 K / 0.40 MPa -> 363.15 K / 0.40 MPa",
            "total_il_pairs": int(len(sub)),
            "positive_delta_pass": int((sub["delta_x"] > 0).sum()),
            "gate_pass": int(gate_pass.sum()),
            "industrial_tier1_pass": int(ind_pass.sum()),
            "top1_pair": "",
            "top1_metric": np.nan,
        })
        ranked = sub[ind_pass].sort_values("f_mass_base", ascending=True).head(10).reset_index(drop=True)
        if not ranked.empty:
            summary_rows[-1]["top1_pair"] = f"{ranked.loc[0, 'cation']}{ranked.loc[0, 'anion']}"
            summary_rows[-1]["top1_metric"] = float(ranked.loc[0, "f_mass_base"])
        for rank_i, r in ranked.iterrows():
            top_rows.append({
                "benchmark": f"Isobaric_{ref}_0.40MPa",
                "rank": int(rank_i + 1),
                "cation": r["cation"],
                "anion": r["anion"],
                "M_IL": float(r["M_IL"]),
                "x_abs_mean": float(r["x_rich_25C"]),
                "x_gen_mean": float(r["x_poor_90C"]),
                "delta_x_or_w": float(r["delta_w_wt"]),
                "metric_name": "f_mass_base",
                "metric_value": float(r["f_mass_base"]),
                "uncertainty_sd": np.nan,
                "industrial_tier1": bool(r["industrial_tier1"]),
            })

    # 2. Primary valid benchmark B: Pressurized Generator Stress Test (P_gen > P_abs)
    prs_path = TAB_DIR / "table_parity_05_pressurized_stress.csv"
    df_prs = _apply_industrial_flags(pd.read_csv(prs_path))
    pos_pass = df_prs["positive_pass"].astype(bool)
    ind_prs = pos_pass & df_prs["industrial_tier1"]
    summary_rows.append({
        "benchmark": "Pressurized_R134a_0.35to0.887MPa",
        "cycle_type": "Standard Pressurized Generator (P_gen > P_abs)",
        "conditions": "298.15 K / 0.35 MPa -> 348.05 K / 0.887 MPa",
        "total_il_pairs": int(len(df_prs)),
        "positive_delta_pass": int(pos_pass.sum()),
        "gate_pass": int(pos_pass.sum()),
        "industrial_tier1_pass": int(ind_prs.sum()),
        "top1_pair": "",
        "top1_metric": np.nan,
    })
    ranked_p = df_prs[ind_prs].sort_values("delta_x_pressurized", ascending=False).head(10).reset_index(drop=True)
    if not ranked_p.empty:
        summary_rows[-1]["top1_pair"] = f"{ranked_p.loc[0, 'cation']}{ranked_p.loc[0, 'anion']}"
        summary_rows[-1]["top1_metric"] = float(ranked_p.loc[0, "delta_x_pressurized"])
    for rank_i, r in ranked_p.iterrows():
        top_rows.append({
            "benchmark": "Pressurized_R134a_0.35to0.887MPa",
            "rank": int(rank_i + 1),
            "cation": r["cation"],
            "anion": r["anion"],
            "M_IL": np.nan,
            "x_abs_mean": float(r["x_rich_25C_035MPa"]),
            "x_gen_mean": float(r["x_poor_75C_089MPa"]),
            "delta_x_or_w": float(r["delta_x_pressurized"]),
            "metric_name": "delta_x_pressurized",
            "metric_value": float(r["delta_x_pressurized"]),
            "uncertainty_sd": np.nan,
            "industrial_tier1": bool(r["industrial_tier1"]),
        })

    # 3. Legacy TSA/PSA Pressure-Swing Desorption Reference (relabeled honestly: P_gen < P_abs)
    cyc_path = TAB_DIR / "table_chemeng_absorption_cycle_f_screening.csv"
    df_cyc = _apply_industrial_flags(pd.read_csv(cyc_path))
    for ref, cond_txt in [
        ("R134a", "298.15 K / 0.50 MPa -> 353.15 K / 0.20 MPa (P_gen < P_abs)"),
        ("R32", "298.15 K / 0.80 MPa -> 353.15 K / 0.30 MPa (P_gen < P_abs)"),
    ]:
        sub = df_cyc[df_cyc["refrigerant"] == ref].copy()
        valid_f = np.isfinite(sub["f_cycle_ratio_mean"]) & (sub["f_cycle_ratio_mean"] <= 35.0) & (sub["f_cycle_ratio_sd"] < 2.0)
        ind_sub = valid_f & sub["industrial_tier1"]
        summary_rows.append({
            "benchmark": f"Legacy_TSAPSA_{ref}",
            "cycle_type": "TSA/PSA Combined Pressure-Swing Desorption (NOT standard cycle)",
            "conditions": cond_txt,
            "total_il_pairs": int(len(sub)),
            "positive_delta_pass": int((sub["delta_w_mass_cap"] > 0).sum()),
            "gate_pass": int(valid_f.sum()),
            "industrial_tier1_pass": int(ind_sub.sum()),
            "top1_pair": "",
            "top1_metric": np.nan,
        })
        ranked_c = sub[ind_sub].sort_values("f_cycle_ratio_mean", ascending=True).head(10).reset_index(drop=True)
        if not ranked_c.empty:
            summary_rows[-1]["top1_pair"] = f"{ranked_c.loc[0, 'cation']}{ranked_c.loc[0, 'anion']}"
            summary_rows[-1]["top1_metric"] = float(ranked_c.loc[0, "f_cycle_ratio_mean"])
        for rank_i, r in ranked_c.iterrows():
            top_rows.append({
                "benchmark": f"Legacy_TSAPSA_{ref}",
                "rank": int(rank_i + 1),
                "cation": r["cation"],
                "anion": r["anion"],
                "M_IL": float(r["M_IL"]),
                "x_abs_mean": float(r["x_abs_mean"]),
                "x_gen_mean": float(r["x_gen_mean"]),
                "delta_x_or_w": float(r["delta_w_mass_cap"]),
                "metric_name": "f_cycle_ratio_mean",
                "metric_value": float(r["f_cycle_ratio_mean"]),
                "uncertainty_sd": float(r["f_cycle_ratio_sd"]),
                "industrial_tier1": bool(r["industrial_tier1"]),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_top = pd.DataFrame(top_rows)
    sum_csv = OUT_DIR / "table_v2_cycle_screening_summary.csv"
    top_csv = OUT_DIR / "table_v2_cycle_screening_top10_industrial.csv"
    df_sum.to_csv(sum_csv, index=False)
    df_top.to_csv(top_csv, index=False)

    print("=== Stage 1 Revised Cycle Screening Summary (Industrial Tier-1 Filtered) ===")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Top-5 Industrial Tier-1 Candidates per Benchmark ===")
    for bm in df_top["benchmark"].unique():
        print(f"\n--- {bm} ---")
        print(
            df_top[(df_top["benchmark"] == bm) & (df_top["rank"] <= 5)][
                ["rank", "cation", "anion", "x_abs_mean", "x_gen_mean", "metric_name", "metric_value", "uncertainty_sd"]
            ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
        )
    print(f"\nSaved to {sum_csv}\nSaved to {top_csv}")


if __name__ == "__main__":
    main()
