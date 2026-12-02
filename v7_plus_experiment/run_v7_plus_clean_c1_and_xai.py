"""
run_v7_plus_clean_c1_and_xai.py — Cation-OOD (Clean-C1) Benchmark + XAI (Attention & 24-Step IG)
==================================================================================================
1. Clean-C1 (Phosphonium cation family holdout, N=384, cation-disjoint train/val/test):
   - V6_Henry (exact Model_v6 + Dataset_v6 Mreduced baseline, 5 seeds 42..46)
   - F1_Shared1p26M_Rat1P_LR5e4_MD15 (5 seeds 42..46)
   - F4_Slim429k_Rat1P_LR5e4_MD25 (5 seeds 42..46)
2. Representative LORO training with checkpoint saving (LORO-R32, LORO-R134a; F1 & F4 x 3 seeds 42..44).
3. Unified XAI extraction (for Clean-C1, LORO-R32, LORO-R134a across F1 & F4):
   - 3-node SolvGNN intermolecular attention (add_self_loops=False verified):
     R_share_A, R_share_C, pair_CA_sym, pair_CR_sym, pair_AR_sym, head_entropy_R
   - 24-step midpoint Integrated Gradients (IG) on atom embeddings:
     * Completeness error check: |sum(IG) - (y_full - y_zero_embed)|
     * Element/topology-level atom IG attribution (Z=5..53, degree)
     * Deletion Faithfulness R_faith (Top-IG masking vs random masking at 25/50/75%)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader as PyGDataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
if (HERE / "datasets" / "full_4444_v7" / "meta_info.csv").is_file():
    ROOT = HERE
else:
    ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(ROOT / "GNN_for_property_prediction")):
    if p not in sys.path:
        sys.path.insert(0, p)

from Dataset_v6 import BASE_FEATURES, MODE_COND_DIM, IL_set_v6  # noqa: E402
from Dataset_v7_plus import (  # noqa: E402
    DecoupledTriDatasetV7Plus,
    build_all_hfc_split,
    build_clean_b1_split,
    build_clean_b2_split,
    build_clean_c1_split,
    build_clean_l2_split,
    build_mapped_1403_loro_split,
    get_v7_plus_dataloader,
)
from Model_v6 import IL_GAT_v6  # noqa: E402
from Model_v7_plus import IL_GAT_v7_Plus  # noqa: E402
from run_v7_plus_pilot import (  # noqa: E402
    PILOT_CONFIGS,
    compute_state_aggregated_metrics,
    run_single,
    set_seed,
)
from run_v7_plus_stage2 import compute_ensemble_metrics, load_1403_mapping, run_all_hfc_and_zeroshot  # noqa: E402

ATOMIC_SYM = {5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def run_v6_henry_clean_c1(
    seed: int,
    split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    whole_v6_set: IL_set_v6,
    meta_2739: pd.DataFrame,
    args,
    out_base: Path,
    task_name: str = "Clean-C1",
) -> dict:
    """Train exact Model_v6 + Henry-Head on Clean OOD indices and save .pth + scalers + predictions."""
    cfg_name = "V6_Henry_Mreduced"
    run_dir = out_base / task_name / f"{cfg_name}_seed{seed}"
    manifest_path = run_dir / "manifest.json"
    if getattr(args, "resume", False) and manifest_path.is_file() and (run_dir / "test_predictions.csv").is_file():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"  [RESUME] Skipping completed {task_name} | {cfg_name} | seed={seed} (test_mae_raw={cached.get('test_mae_raw')})")
        return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    tr_idx, va_idx, te_idx = split_indices

    # Fit scalers strictly on tr_idx (matching run_ablation.py)
    whole_v6_set.fit_scalers(tr_idx, save_dir=str(run_dir))

    tr_sub = torch.utils.data.Subset(whole_v6_set, tr_idx.tolist())
    va_sub = torch.utils.data.Subset(whole_v6_set, va_idx.tolist())
    te_sub = torch.utils.data.Subset(whole_v6_set, te_idx.tolist())

    drop_last_tr = (len(tr_idx) % args.batch_size == 1)
    tr_loader = PyGDataLoader(tr_sub, batch_size=args.batch_size, shuffle=True, drop_last=drop_last_tr)
    va_loader = PyGDataLoader(va_sub, batch_size=args.batch_size, shuffle=False)
    te_loader = PyGDataLoader(te_sub, batch_size=args.batch_size, shuffle=False)

    model_args = {
        "emb_dim": 300,
        "dropout_rate": 0.2,
        "pool": "global",
        "add_global": True,
        "no_mol_embedding": False,
        "descriptor_mode": "Mreduced",
        "cond_dim": MODE_COND_DIM["Mreduced"],
        "edge_dim": 3,
        "use_interaction": False,
        "use_sigmoid": False,
        "use_cond_dropout": False,
        "cond_dropout_p": 0.3,
        "use_layernorm": False,
        "use_henry_head": True,
        "use_graph_ln": False,
        "use_adaptive_gate": False,
        "base_feature_names": BASE_FEATURES,
    }
    model = IL_GAT_v6(model_args).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-5)
    criterion = nn.HuberLoss(delta=0.05)

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_weights = None
    best_epoch = 0
    patience_counter = 0
    t0 = time.time()

    def _eval_v6(loader):
        model.eval()
        loss_sum, n_cnt = 0.0, 0
        preds, trues = [], []
        with torch.no_grad():
            for graph, cond, label in loader:
                graph = graph.to(device)
                cond = cond.to(device)
                label = label.to(device)
                out = model(graph, cond).view(-1)
                loss = criterion(out, label.view(-1))
                bs = label.numel()
                loss_sum += float(loss.item()) * bs
                n_cnt += bs
                preds.append(out.cpu().numpy())
                trues.append(label.view(-1).cpu().numpy())
        return loss_sum / max(n_cnt, 1), np.concatenate(preds), np.concatenate(trues)

    for ep in range(1, args.epoch + 1):
        model.train()
        tr_sum, tr_cnt = 0.0, 0
        for graph, cond, label in tr_loader:
            graph = graph.to(device)
            cond = cond.to(device)
            label = label.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(graph, cond).view(-1)
            loss = criterion(out, label.view(-1))
            loss.backward()
            optimizer.step()
            bs = label.numel()
            tr_sum += float(loss.item()) * bs
            tr_cnt += bs
        scheduler.step()
        tr_loss = tr_sum / max(tr_cnt, 1)
        va_loss, _, _ = _eval_v6(va_loader)

        if np.isfinite(va_loss) and va_loss < best_val_loss:
            best_val_loss = va_loss
            best_train_loss = tr_loss
            best_epoch = ep
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if ep == 1 or ep % 10 == 0 or patience_counter >= args.patience or ep == args.epoch:
            print(
                f"  [{task_name} | {cfg_name} | s{seed}] ep={ep:03d}/{args.epoch} ({time.time()-t0:.1f}s) "
                f"tr_loss={tr_loss:.5f} val_loss={va_loss:.5f}"
            )
        if patience_counter >= args.patience:
            break

    total_sec = time.time() - t0
    assert best_weights is not None
    torch.save(best_weights, run_dir / "best_model.pth")
    model.load_state_dict(best_weights)

    _, va_p, va_y = _eval_v6(va_loader)
    _, te_p, te_y = _eval_v6(te_loader)
    meta_va = meta_2739.iloc[va_idx].reset_index(drop=True)
    meta_te = meta_2739.iloc[te_idx].reset_index(drop=True)

    va_df = meta_va[["sample_id", "cation", "anion", "refrigerant", "T_K", "P_MPa", "x1"]].copy()
    va_df["y_true"] = va_y
    va_df["y_pred_raw"] = va_p
    va_m = compute_state_aggregated_metrics(va_df)

    te_df = meta_te[["sample_id", "cation", "anion", "refrigerant", "T_K", "P_MPa", "x1"]].copy()
    te_df["y_true"] = te_y
    te_df["y_pred_raw"] = te_p
    te_df["y_pred_clip"] = np.clip(te_p, 0.0, 1.0)
    te_df["abs_error_raw"] = np.abs(te_y - te_p)
    te_df["abs_error_clip"] = np.abs(te_y - te_df["y_pred_clip"].to_numpy())
    te_df.to_csv(run_dir / "test_predictions.csv", index=False)
    te_m = compute_state_aggregated_metrics(te_df)

    rec = {
        "task": task_name,
        "config": cfg_name,
        "seed": seed,
        "n_params": n_params,
        "feature_mode": "mreduced_12",
        "head_type": "henry_v6",
        "best_epoch": best_epoch,
        "epochs_run": ep,
        "sec_total": round(total_sec, 2),
        "sec_per_epoch": round(total_sec / max(ep, 1), 3),
        "train_loss_at_best": round(best_train_loss, 6),
        "val_loss_best": round(best_val_loss, 6),
        "val_mae_raw": round(va_m["mae_raw"], 5),
        "train_val_loss_gap": round(best_val_loss - best_train_loss, 6),
        "test_mae_raw": round(te_m["mae_raw"], 5),
        "test_r2_raw": round(te_m["r2_raw"], 5),
        "test_mae_clip": round(te_m["mae_clip"], 5),
        "test_r2_clip": round(te_m["r2_clip"], 5),
        "test_bias_raw": round(te_m["bias_raw"], 5),
        "viol_lt0": te_m["viol_lt0"],
        "viol_gt1": te_m["viol_gt1"],
        "max_pred": round(te_m["max_pred"], 4),
        "graph_reliance_ratio": float("nan"),
    }
    (run_dir / "manifest.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def extract_inter_attention_for_run(
    model: IL_GAT_v7_Plus,
    loader,
    meta_te: pd.DataFrame,
    device: torch.device,
) -> pd.DataFrame:
    """Extract 3-node SolvGNN attention weights (verified add_self_loops=False -> exact 6 directed edges/sample)."""
    model.eval()
    rows = []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            for k in ("cat", "ani", "ref", "state", "desc", "p_raw", "pr_raw", "label"):
                batch[k] = batch[k].to(device)
            out = model(batch, return_attention=True)
            edge_idx_attn, alpha = model._last_inter_attention
            B = batch["state"].size(0)
            # Edges per sample with add_self_loops=False: [0:C->A, 1:A->C, 2:C->R, 3:R->C, 4:A->R, 5:R->A]
            assert edge_idx_attn.size(1) == 6 * B, (
                f"Expected 6 edges per graph (add_self_loops=False), got {edge_idx_attn.size(1)} for B={B}"
            )
            alpha_h = alpha.view(B, 6, model.heads)          # (B, 6, H)
            alpha_m = alpha_h.mean(dim=-1).cpu().numpy()     # (B, 6)

            # Per-head entropy for edges targeting R (edges 2:C->R, 4:A->R)
            r_pair = alpha_h[:, [2, 4], :].clamp(min=1e-9)   # (B, 2, H)
            r_ent = (-torch.sum(r_pair * torch.log(r_pair), dim=1)).mean(dim=-1).cpu().numpy()

            preds = out.cpu().numpy()
            for i in range(B):
                m_row = meta_te.iloc[offset + i]
                w = alpha_m[i]
                r_share_c = float(w[2])
                r_share_a = float(w[4])
                pair_ca = 0.5 * float(w[0] + w[1])
                pair_cr = 0.5 * float(w[2] + w[3])
                pair_ar = 0.5 * float(w[4] + w[5])
                pair_sum = pair_ca + pair_cr + pair_ar + 1e-12
                rows.append({
                    "sample_id": m_row["sample_id"],
                    "cation": m_row["cation"],
                    "anion": m_row["anion"],
                    "refrigerant": m_row["refrigerant"],
                    "T_K": float(m_row["T_K"]),
                    "P_MPa": float(m_row["P_MPa"]),
                    "y_true": float(batch["label"][i].cpu().item()),
                    "y_pred": float(preds[i]),
                    "alpha_C_to_A": float(w[0]),
                    "alpha_A_to_C": float(w[1]),
                    "alpha_C_to_R": r_share_c,
                    "alpha_R_to_C": float(w[3]),
                    "alpha_A_to_R": r_share_a,
                    "alpha_R_to_A": float(w[5]),
                    "R_share_A": r_share_a,
                    "R_share_C": r_share_c,
                    "ratio_AR_to_CR": r_share_a / (r_share_c + 1e-8),
                    "pair_CA_sym": pair_ca / pair_sum,
                    "pair_CR_sym": pair_cr / pair_sum,
                    "pair_AR_sym": pair_ar / pair_sum,
                    "head_entropy_R": float(r_ent[i]),
                })
            offset += B
    return pd.DataFrame(rows)


def extract_ig_and_fidelity_for_run(
    model: IL_GAT_v7_Plus,
    loader,
    meta_te: pd.DataFrame,
    device: torch.device,
    ig_steps: int = 24,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Compute 24-step midpoint Integrated Gradients on atom embeddings, verify completeness,
    and evaluate Top-IG vs Random atom deletion faithfulness (R_faith) at 25%, 50%, 75% masking.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    atom_rows = []
    sample_rows = []
    del_ig = {0.25: [], 0.50: [], 0.75: []}
    del_rand = {0.25: [], 0.50: [], 0.75: []}
    offset = 0

    for batch in loader:
        for k in ("cat", "ani", "ref", "state", "desc", "p_raw", "pr_raw", "label"):
            batch[k] = batch[k].to(device)
        B = batch["state"].size(0)

        with torch.no_grad():
            (hc0, ha0, hr0), (ec, ea, er) = model.embed_all_components(batch)
            y_full = model(batch).detach()
            y_zero = model(
                batch,
                override_atom_embeds=(torch.zeros_like(hc0), torch.zeros_like(ha0), torch.zeros_like(hr0)),
                override_edge_embeds=(ec, ea, er),
            ).detach()

        gc_sum = torch.zeros_like(hc0)
        ga_sum = torch.zeros_like(ha0)
        gr_sum = torch.zeros_like(hr0)

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(ig_steps)
        t_pts = 0.5 * (gl_nodes + 1.0)
        w_pts = 0.5 * gl_weights

        for alpha_k, w_k in zip(t_pts, w_pts):
            hc_k = (hc0 * float(alpha_k)).detach().requires_grad_(True)
            ha_k = (ha0 * float(alpha_k)).detach().requires_grad_(True)
            hr_k = (hr0 * float(alpha_k)).detach().requires_grad_(True)
            out_k = model(
                batch,
                override_atom_embeds=(hc_k, ha_k, hr_k),
                override_edge_embeds=(ec, ea, er),
            )
            loss_sum = out_k.sum()
            grads = torch.autograd.grad(loss_sum, (hc_k, ha_k, hr_k))
            gc_sum += grads[0].detach() * float(w_k)
            ga_sum += grads[1].detach() * float(w_k)
            gr_sum += grads[2].detach() * float(w_k)

        ig_cat = (hc0 * gc_sum).sum(dim=-1).cpu().numpy()  # (N_cat_atoms,)
        ig_ani = (ha0 * ga_sum).sum(dim=-1).cpu().numpy()
        ig_ref = (hr0 * gr_sum).sum(dim=-1).cpu().numpy()

        b_cat = batch["cat"].batch.cpu().numpy()
        b_ani = batch["ani"].batch.cpu().numpy()
        b_ref = batch["ref"].batch.cpu().numpy()
        x_cat = batch["cat"].x.cpu().numpy()
        x_ani = batch["ani"].x.cpu().numpy()
        x_ref = batch["ref"].x.cpu().numpy()

        y_full_np = y_full.cpu().numpy()
        y_zero_np = y_zero.cpu().numpy()

        # Precompute atom index slices per sample in batch
        comp_info = [
            ("cation", ig_cat, b_cat, x_cat, hc0),
            ("anion", ig_ani, b_ani, x_ani, ha0),
            ("refrigerant", ig_ref, b_ref, x_ref, hr0),
        ]

        # Deletion Faithfulness check on this batch across 25%, 50%, 75% masking
        for frac in (0.25, 0.50, 0.75):
            mc_ig = torch.ones((hc0.size(0), 1), device=device)
            ma_ig = torch.ones((ha0.size(0), 1), device=device)
            mr_ig = torch.ones((hr0.size(0), 1), device=device)
            mc_rn = torch.ones((hc0.size(0), 1), device=device)
            ma_rn = torch.ones((ha0.size(0), 1), device=device)
            mr_rn = torch.ones((hr0.size(0), 1), device=device)

            for i in range(B):
                c_pos = np.where(b_cat == i)[0]
                a_pos = np.where(b_ani == i)[0]
                r_pos = np.where(b_ref == i)[0]
                all_scores = np.concatenate([
                    np.abs(ig_cat[c_pos]), np.abs(ig_ani[a_pos]), np.abs(ig_ref[r_pos])
                ])
                n_tot = len(all_scores)
                k_mask = max(1, int(round(frac * n_tot)))
                top_order = np.argsort(-all_scores)[:k_mask]
                rand_order = rng.choice(n_tot, size=k_mask, replace=False)

                n_c, n_a = len(c_pos), len(a_pos)
                for idx_arr, (mc, ma, mr) in ((top_order, (mc_ig, ma_ig, mr_ig)), (rand_order, (mc_rn, ma_rn, mr_rn))):
                    for idx_g in idx_arr:
                        if idx_g < n_c:
                            mc[c_pos[idx_g], 0] = 0.0
                        elif idx_g < n_c + n_a:
                            ma[a_pos[idx_g - n_c], 0] = 0.0
                        else:
                            mr[r_pos[idx_g - n_c - n_a], 0] = 0.0

            with torch.no_grad():
                y_ig_m = model(
                    batch,
                    override_atom_embeds=(hc0 * mc_ig, ha0 * ma_ig, hr0 * mr_ig),
                    override_edge_embeds=(ec, ea, er),
                ).cpu().numpy()
                y_rn_m = model(
                    batch,
                    override_atom_embeds=(hc0 * mc_rn, ha0 * ma_rn, hr0 * mr_rn),
                    override_edge_embeds=(ec, ea, er),
                ).cpu().numpy()
            del_ig[frac].extend(np.abs(y_ig_m - y_full_np).tolist())
            del_rand[frac].extend(np.abs(y_rn_m - y_full_np).tolist())

        # Collect per-sample completeness & per-atom IG records
        for i in range(B):
            m_row = meta_te.iloc[offset + i]
            c_idx = np.where(b_cat == i)[0]
            a_idx = np.where(b_ani == i)[0]
            r_idx = np.where(b_ref == i)[0]

            s_c = float(np.sum(ig_cat[c_idx]))
            s_a = float(np.sum(ig_ani[a_idx]))
            s_r = float(np.sum(ig_ref[r_idx]))
            a_c = float(np.sum(np.abs(ig_cat[c_idx])))
            a_a = float(np.sum(np.abs(ig_ani[a_idx])))
            a_r = float(np.sum(np.abs(ig_ref[r_idx])))
            a_tot = a_c + a_a + a_r + 1e-12

            ig_total = s_c + s_a + s_r
            delta_y = float(y_full_np[i] - y_zero_np[i])
            comp_err = abs(ig_total - delta_y)
            sample_rows.append({
                "sample_id": m_row["sample_id"],
                "cation": m_row["cation"],
                "anion": m_row["anion"],
                "refrigerant": m_row["refrigerant"],
                "P_MPa": float(m_row["P_MPa"]),
                "delta_y_graph_embed": delta_y,
                "ig_sum": ig_total,
                "completeness_abs_err": comp_err,
                "ig_cat_signed": s_c,
                "ig_ani_signed": s_a,
                "ig_ref_signed": s_r,
                "ig_cat_abs_share": a_c / a_tot,
                "ig_ani_abs_share": a_a / a_tot,
                "ig_ref_abs_share": a_r / a_tot,
            })

            for cname, ig_arr, b_arr, x_arr in (
                ("cation", ig_cat, c_idx, x_cat),
                ("anion", ig_ani, a_idx, x_ani),
                ("refrigerant", ig_ref, r_idx, x_ref),
            ):
                for local_k, pos in enumerate(b_arr):
                    z = int(x_arr[pos, 0])
                    deg = int(x_arr[pos, 3])
                    atom_rows.append({
                        "sample_id": m_row["sample_id"],
                        "cation": str(m_row["cation"]),
                        "anion": str(m_row["anion"]),
                        "refrigerant": str(m_row["refrigerant"]),
                        "component": cname,
                        "atom_idx": local_k,
                        "atomic_num": z,
                        "element": ATOMIC_SYM.get(z, f"Z{z}"),
                        "degree": deg,
                        "ig_signed": float(ig_arr[pos]),
                        "ig_abs": float(abs(ig_arr[pos])),
                    })
        offset += B

    s_df = pd.DataFrame(sample_rows)
    a_df = pd.DataFrame(atom_rows)
    faith = {}
    mean_ig_drop, mean_rn_drop = [], []
    for frac in (0.25, 0.50, 0.75):
        m_ig = float(np.mean(del_ig[frac]))
        m_rn = float(np.mean(del_rand[frac]))
        key = int(frac * 100)
        faith[f"del_ig_{key}pct"] = m_ig
        faith[f"del_rand_{key}pct"] = m_rn
        mean_ig_drop.append(m_ig)
        mean_rn_drop.append(m_rn)
    faith["R_faith"] = float(np.mean(mean_ig_drop) / (np.mean(mean_rn_drop) + 1e-12))
    faith["completeness_mae"] = float(s_df["completeness_abs_err"].mean())
    faith["completeness_rel_err"] = float(
        s_df["completeness_abs_err"].sum() / (s_df["delta_y_graph_embed"].abs().sum() + 1e-12)
    )
    return s_df, a_df, faith


def main():
    parser = argparse.ArgumentParser(description="Clean-C1 (Cation-OOD + V6 Baseline) & XAI Extraction")
    parser.add_argument("--mode", choices=["clean_c1_xai", "fix_verify", "v6_ood_bench"], default="clean_c1_xai")
    parser.add_argument("--c1_seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--xai_loro_seeds", type=str, default="42,43,44")
    parser.add_argument("--loro_refs", type=str, default="R32,R134a")
    parser.add_argument("--hfc_seeds", type=str, default="42,43,44")
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--min_epoch", type=int, default=10)
    parser.add_argument("--ig_steps", type=int, default=32)
    parser.add_argument("--num_threads", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output_dir", type=str, default="")
    args = parser.parse_args()

    if not args.output_dir:
        args.output_dir = {
            "fix_verify": "v7_plus_experiment/fix_verify_results",
            "v6_ood_bench": "v7_plus_experiment/v6_ood_bench_results",
        }.get(args.mode, "v7_plus_experiment/clean_c1_xai_results")

    if not torch.cuda.is_available() or args.device == "cpu":
        torch.set_num_threads(args.num_threads)

    hfc_dir = ROOT / "processed_tri_data_hfc2739"
    raw_data = np.load(hfc_dir / "data.npy", allow_pickle=True)
    raw_label = np.load(hfc_dir / "label.npy", allow_pickle=True)
    meta_2739 = pd.read_csv(hfc_dir / "meta_info.csv")

    mapped_1403 = load_1403_mapping(meta_2739, raw_label)
    c1_split = build_clean_c1_split(meta_2739)
    loro_refs = [r.strip() for r in args.loro_refs.split(",") if r.strip()]
    loro_splits = {f"LORO-{r}": build_mapped_1403_loro_split(ROOT, r, meta_2739, mapped_1403) for r in loro_refs}

    out_arg = Path(args.output_dir)
    out_base = out_arg if out_arg.is_absolute() else ROOT / out_arg
    out_base.mkdir(parents=True, exist_ok=True)

    c1_seeds = [int(s.strip()) for s in args.c1_seeds.split(",") if s.strip()]
    loro_seeds = [int(s.strip()) for s in args.xai_loro_seeds.split(",") if s.strip()]
    hfc_seeds = [int(s.strip()) for s in args.hfc_seeds.split(",") if s.strip()]

    mol_cache: dict = {}
    records: list[dict] = []

    if args.mode == "v6_ood_bench":
        whole_v6_set = IL_set_v6(path=str(hfc_dir), args={"descriptor_mode": "Mreduced", "add_global": True, "edge_dim": 3})
        ood_splits = {
            "Clean-B1": build_clean_b1_split(ROOT, meta_2739),
            "Clean-B2": build_clean_b2_split(ROOT, meta_2739),
            "Clean-L2": build_clean_l2_split(ROOT, meta_2739),
        }
        for tname, sp in ood_splits.items():
            print(f"\n==================== TASK: {tname} V6_Henry (tr={len(sp[0])}, va={len(sp[1])}, te={len(sp[2])}) ====================")
            for seed in c1_seeds:
                records.append(run_v6_henry_clean_c1(seed, sp, whole_v6_set, meta_2739, args, out_base, task_name=tname))
                pd.DataFrame(records).to_csv(out_base / "runs_raw.csv", index=False)
        df_raw = pd.DataFrame(records)
        df_raw.to_csv(out_base / "runs_raw.csv", index=False)
        sum_rows = []
        for (tname, cname), grp in df_raw.groupby(["task", "config"], sort=False):
            seeds_used = grp["seed"].astype(int).tolist()
            r = {
                "task": tname, "config": cname, "n_seeds": len(grp), "n_params": int(grp["n_params"].iloc[0]),
                "test_mae_raw_mean": float(grp["test_mae_raw"].mean()),
                "test_mae_raw_std": float(grp["test_mae_raw"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "test_r2_raw_mean": float(grp["test_r2_raw"].mean()),
                "test_r2_raw_std": float(grp["test_r2_raw"].std(ddof=1)) if len(grp) > 1 else 0.0,
                "test_mae_clip_mean": float(grp["test_mae_clip"].mean()),
                "test_r2_clip_mean": float(grp["test_r2_clip"].mean()),
                "viol_total": int((grp["viol_lt0"] + grp["viol_gt1"]).sum()),
            }
            r.update(compute_ensemble_metrics(out_base, tname, cname, seeds_used))
            sum_rows.append(r)
        sum_df = pd.DataFrame(sum_rows)
        sum_df.to_csv(out_base / "summary_mean_sd.csv", index=False)
        (out_base / "clean_c1_and_xai_report.md").write_text(
            "# V6_Henry Clean-B1/B2/L2 Benchmark\n\n```text\n" + sum_df.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n",
            encoding="utf-8",
        )
        print(f"\nSaved V6 OOD benchmark outputs to {out_base}")
        return

    if args.mode == "fix_verify":
        v7_cfgs = ["F1Fix_Shared1p26M_SiLULNRes_MD15", "F4Fix_Slim429k_SiLULNRes_MD25"]
        run_v6 = False
        run_all_hfc = True
    else:
        v7_cfgs = ["F1_Shared1p26M_Rat1P_LR5e4_MD15", "F4_Slim429k_Rat1P_LR5e4_MD25"]
        run_v6 = True
        run_all_hfc = False

    mol_cache: dict = {}
    records: list[dict] = []

    # ---- Part 1: Clean-C1 ----
    print(f"\n==================== TASK: Clean-C1 (tr={len(c1_split[0])}, va={len(c1_split[1])}, te={len(c1_split[2])}) ====================")
    if run_v6:
        whole_v6_set = IL_set_v6(path=str(hfc_dir), args={"descriptor_mode": "Mreduced", "add_global": True, "edge_dim": 3})
        for seed in c1_seeds:
            records.append(run_v6_henry_clean_c1(seed, c1_split, whole_v6_set, meta_2739, args, out_base))
            pd.DataFrame(records).to_csv(out_base / "runs_raw.csv", index=False)

    for cfg_name in v7_cfgs:
        for seed in c1_seeds:
            records.append(run_single("Clean-C1", cfg_name, PILOT_CONFIGS[cfg_name], seed, c1_split, raw_data, raw_label, meta_2739, mol_cache, args, out_base))
            pd.DataFrame(records).to_csv(out_base / "runs_raw.csv", index=False)

    # ---- Part 2: LORO-R32 & LORO-R134a ----
    for tname, sp in loro_splits.items():
        print(f"\n==================== TASK: {tname} (tr={len(sp[0])}, va={len(sp[1])}, te={len(sp[2])}) ====================")
        for cfg_name in v7_cfgs:
            for seed in loro_seeds:
                records.append(run_single(tname, cfg_name, PILOT_CONFIGS[cfg_name], seed, sp, raw_data, raw_label, meta_2739, mol_cache, args, out_base))
                pd.DataFrame(records).to_csv(out_base / "runs_raw.csv", index=False)

    # ---- Part 2b (fix_verify): All-HFC -> HFO-1106 & Stage2-599 ----
    if run_all_hfc:
        ds4_dir = ROOT / "datasets" / "full_4444_v7"
        raw_data_4444 = np.load(ds4_dir / "data.npy", allow_pickle=True)
        raw_label_4444 = np.load(ds4_dir / "label.npy", allow_pickle=True)
        meta_4444 = pd.read_csv(ds4_dir / "meta_info.csv")
        hfc_sp = build_all_hfc_split(meta_4444)
        print(f"\n==================== TASK: All-HFC -> HFO(1106) & Stage2(599) (tr={len(hfc_sp[0])}, va={len(hfc_sp[1])}) ====================")
        for cfg_name in v7_cfgs:
            for seed in hfc_seeds:
                zs_recs = run_all_hfc_and_zeroshot(
                    cfg_name, PILOT_CONFIGS[cfg_name], seed, hfc_sp,
                    raw_data_4444, raw_label_4444, meta_4444, mol_cache, args, out_base,
                )
                records.extend(zs_recs)
                pd.DataFrame(records).to_csv(out_base / "runs_raw.csv", index=False)

    df_raw = pd.DataFrame(records)
    df_raw.to_csv(out_base / "runs_raw.csv", index=False)

    # Summary table
    sum_rows = []
    for (tname, cname), grp in df_raw.groupby(["task", "config"], sort=False):
        seeds_used = grp["seed"].astype(int).tolist()
        r = {
            "task": tname,
            "config": cname,
            "n_seeds": len(grp),
            "n_params": int(grp["n_params"].iloc[0]),
            "test_mae_raw_mean": float(grp["test_mae_raw"].mean()),
            "test_mae_raw_std": float(grp["test_mae_raw"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "test_r2_raw_mean": float(grp["test_r2_raw"].mean()),
            "test_r2_raw_std": float(grp["test_r2_raw"].std(ddof=1)) if len(grp) > 1 else 0.0,
            "test_mae_clip_mean": float(grp["test_mae_clip"].mean()),
            "test_r2_clip_mean": float(grp["test_r2_clip"].mean()),
            "viol_total": int((grp["viol_lt0"] + grp["viol_gt1"]).sum()),
            "graph_reliance_mean": float(grp["graph_reliance_ratio"].mean()) if grp["graph_reliance_ratio"].notna().any() else float("nan"),
            "true_graph_rel_mean": float(grp["true_graph_reliance_ratio"].mean()) if "true_graph_reliance_ratio" in grp.columns and grp["true_graph_reliance_ratio"].notna().any() else float("nan"),
        }
        r.update(compute_ensemble_metrics(out_base, tname, cname, seeds_used))
        sum_rows.append(r)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out_base / "summary_mean_sd.csv", index=False)

    # ---- Part 3: XAI Extraction + Encoder Health Probe ----
    print(f"\n==================== XAI EXTRACTION & ENCODER HEALTH PROBE (IG_steps={args.ig_steps}) ====================")
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    xai_dir = out_base / "xai_outputs"
    xai_dir.mkdir(parents=True, exist_ok=True)

    task_map = {"Clean-C1": (c1_split, c1_seeds), **{t: (sp, loro_seeds) for t, sp in loro_splits.items()}}
    attn_summaries, faith_rows, atom_agg_rows = [], [], []

    for tname, (sp, tseeds) in task_map.items():
        tr_idx, _, te_idx = sp
        meta_te = meta_2739.iloc[te_idx].reset_index(drop=True)
        for cfg_name in v7_cfgs:
            cfg = PILOT_CONFIGS[cfg_name]
            ds_tr_meta = DecoupledTriDatasetV7Plus(raw_data, raw_label, tr_idx[:1], feature_mode=cfg["feature_mode"], mol_cache=mol_cache)
            ds_te = DecoupledTriDatasetV7Plus(raw_data, raw_label, te_idx, feature_mode=cfg["feature_mode"], mol_cache=mol_cache)
            seed_attns, seed_ig_samples, seed_ig_atoms = [], [], []
            hc_stds, ha_stds, hr_stds, shuf_dys = [], [], [], []
            for seed in tseeds:
                run_dir = out_base / tname / f"{cfg_name}_seed{seed}"
                ds_te.apply_scalers(run_dir / "scalers.pkl")
                te_loader = get_v7_plus_dataloader(ds_te, batch_size=args.batch_size, shuffle=False)
                full_loader = get_v7_plus_dataloader(ds_te, batch_size=len(ds_te), shuffle=False)

                model = IL_GAT_v7_Plus({**cfg, "state_dim": ds_tr_meta.state_dim, "desc_dim": ds_tr_meta.desc_dim, "dropout_rate": 0.2}).to(device)
                model.load_state_dict(torch.load(run_dir / "best_model.pth", map_location=device))
                model.eval()

                # Encoder liveness / non-collapse check
                with torch.no_grad():
                    fb = next(iter(full_loader))
                    for k in ("cat", "ani", "ref", "state", "desc", "p_raw", "pr_raw", "label"):
                        fb[k] = fb[k].to(device)
                    hc_stds.append(float(model._encode_component(fb["cat"], 0).std(dim=0).mean().item()))
                    ha_stds.append(float(model._encode_component(fb["ani"], 1).std(dim=0).mean().item()))
                    hr_stds.append(float(model._encode_component(fb["ref"], 2).std(dim=0).mean().item()))
                    y_f = model(fb)
                    y_s = model(fb, override_shuffle_graph=True)
                    shuf_dys.append(float(torch.abs(y_f - y_s).mean().item()))

                adf = extract_inter_attention_for_run(model, te_loader, meta_te, device)
                adf["seed"] = seed
                seed_attns.append(adf)

                sdf, atdf, fdict = extract_ig_and_fidelity_for_run(model, te_loader, meta_te, device, ig_steps=args.ig_steps, seed=seed)
                sdf["seed"] = seed
                atdf["seed"] = seed
                seed_ig_samples.append(sdf)
                seed_ig_atoms.append(atdf)
                faith_rows.append({"task": tname, "config": cfg_name, "seed": seed, **fdict})
                print(
                    f"  [XAI] {tname} | {cfg_name} | s{seed}: R_share_A={adf['R_share_A'].mean():.3f} (sd={adf['R_share_A'].std():.4f}) | "
                    f"std(hc/ha/hr)=({hc_stds[-1]:.3f}/{ha_stds[-1]:.3f}/{hr_stds[-1]:.3f}) | "
                    f"dy_shuf={shuf_dys[-1]:.4f} | R_faith={fdict['R_faith']:.2f}x"
                )

            all_attn = pd.concat(seed_attns, ignore_index=True)
            all_attn.to_csv(xai_dir / f"attn_{tname}_{cfg_name}.csv", index=False)
            all_sdf = pd.concat(seed_ig_samples, ignore_index=True)
            all_sdf.to_csv(xai_dir / f"ig_samples_{tname}_{cfg_name}.csv", index=False)
            all_atdf = pd.concat(seed_ig_atoms, ignore_index=True)

            attn_summaries.append({
                "task": tname,
                "config": cfg_name,
                "std_hc": float(np.mean(hc_stds)),
                "std_ha": float(np.mean(ha_stds)),
                "std_hr": float(np.mean(hr_stds)),
                "dy_graph_shuffle": float(np.mean(shuf_dys)),
                "R_share_A_mean": float(all_attn["R_share_A"].mean()),
                "R_share_A_std": float(all_attn["R_share_A"].std()),
                "R_share_C_mean": float(all_attn["R_share_C"].mean()),
                "ratio_AR_to_CR_mean": float(all_attn["ratio_AR_to_CR"].mean()),
                "pair_CA_sym_mean": float(all_attn["pair_CA_sym"].mean()),
                "pair_CR_sym_mean": float(all_attn["pair_CR_sym"].mean()),
                "pair_AR_sym_mean": float(all_attn["pair_AR_sym"].mean()),
                "head_entropy_R_mean": float(all_attn["head_entropy_R"].mean()),
                "ig_cat_abs_share": float(all_sdf["ig_cat_abs_share"].mean()),
                "ig_ani_abs_share": float(all_sdf["ig_ani_abs_share"].mean()),
                "ig_ref_abs_share": float(all_sdf["ig_ref_abs_share"].mean()),
            })

            grp_atom = all_atdf.groupby(["component", "element", "degree"], as_index=False).agg(
                n_atom_obs=("ig_abs", "count"),
                ig_signed_mean=("ig_signed", "mean"),
                ig_abs_mean=("ig_abs", "mean"),
            )
            grp_atom["task"] = tname
            grp_atom["config"] = cfg_name
            atom_agg_rows.append(grp_atom)

    attn_sum_df = pd.DataFrame(attn_summaries)
    faith_df = pd.DataFrame(faith_rows)
    atom_agg_df = pd.concat(atom_agg_rows, ignore_index=True)
    attn_sum_df.to_csv(xai_dir / "xai_attention_and_component_ig_summary.csv", index=False)
    faith_df.to_csv(xai_dir / "xai_ig_fidelity_summary.csv", index=False)
    atom_agg_df.to_csv(xai_dir / "xai_atom_element_degree_ig.csv", index=False)

    # Render Markdown report
    faith_agg = faith_df.groupby(["task", "config"], as_index=False, sort=False).mean(numeric_only=True)
    md = [
        f"# V7-Plus Report (mode={args.mode})\n",
        "## 1. Performance Summary\n",
        "```text\n" + sum_df.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n",
        "## 2. Encoder Health, Intermolecular Attention & Component IG Share\n",
        "```text\n" + attn_sum_df.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n",
        "## 3. Integrated Gradients Completeness & Deletion Faithfulness (`R_faith`)\n",
        "```text\n" + faith_agg.to_string(index=False, float_format=lambda x: f"{x:.4f}") + "\n```\n",
    ]
    (out_base / "clean_c1_and_xai_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved Clean-C1 & XAI outputs to {out_base}")


if __name__ == "__main__":
    main()
