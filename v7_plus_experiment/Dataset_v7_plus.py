"""
Dataset_v7_plus.py — Isolated V7-Plus Dataset, Exact Mappings, and Clean Split Builders
=======================================================================================
Strictly aligned with V6 22-dim feature indexing ([3, 4, 20, 21, 19] for T, P, Tr, Pr, omega
and [5..11] for the 7 molecular shortcut descriptors). Preserves unscaled P_raw and Pr_raw,
validates graph/tensor layout assertions, deduplicates/pre-caches PyG molecular subgraphs,
and enforces leakage-free 1403->2739 mapping and Clean-B1 anion-grouped validation splits.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

FEATURE_SCHEMA = {
    "T": 3, "P": 4,
    "ref_charge": 5, "ref_logp": 6, "ani_mw": 7, "cat_charge": 8, "cat_tpsa": 9,
    "ref_MW": 10, "cat_MW": 11,
    "ref_dipole": 12, "ref_polarizability": 13, "ref_volume": 14,
    "deltaE_anion": 15, "deltaE_cation": 16,
    "Tc": 17, "Pc": 18, "omega": 19,
    "Tr": 20, "Pr": 21,
}

# Exact ordering matches Dataset_v6 Mreduced: [T, P] + 7 mol desc + [Tr, Pr, omega]
THERMO5_INDICES = [FEATURE_SCHEMA[k] for k in ("T", "P", "Tr", "Pr", "omega")]  # [3, 4, 20, 21, 19]
STATE2_INDICES = [FEATURE_SCHEMA["T"], FEATURE_SCHEMA["P"]]                       # [3, 4]
DESC7_INDICES = [FEATURE_SCHEMA[k] for k in (
    "ref_charge", "ref_logp", "ani_mw", "cat_charge", "cat_tpsa", "ref_MW", "cat_MW"
)]  # [5, 6, 7, 8, 9, 10, 11]

FEATURE_MODES = {
    "m0_9": (STATE2_INDICES, DESC7_INDICES),
    "mreduced_12": (THERMO5_INDICES, DESC7_INDICES),
    "thermo5": (THERMO5_INDICES, []),
}


def exact_state_keys_from_meta(meta: pd.DataFrame) -> list[tuple[str, str, str, float, float]]:
    """Return unrounded exact physical-state tuples (cat, ani, ref, T_K, P_MPa)."""
    c_col = "cation" if "cation" in meta.columns else "IL cation"
    a_col = "anion" if "anion" in meta.columns else "IL anion"
    r_col = "refrigerant" if "refrigerant" in meta.columns else "Refrigerant"
    t_col = "T_K" if "T_K" in meta.columns else "T (K)"
    p_col = "P_MPa" if "P_MPa" in meta.columns else "P (MPa)"
    return list(zip(
        meta[c_col].astype(str).str.strip(),
        meta[a_col].astype(str).str.strip(),
        meta[r_col].astype(str).str.strip(),
        meta[t_col].astype(float),
        meta[p_col].astype(float),
    ))


def build_exact_1403_to_2739_map(
    meta_1403: pd.DataFrame,
    meta_2739: pd.DataFrame,
    lbl_1403: np.ndarray,
    lbl_2739: np.ndarray,
) -> np.ndarray:
    """Consuming 1:1 row mapping from V6 1403 rows to HFC-2739 row indices."""
    if len(meta_1403) != 1403 or len(lbl_1403) != 1403:
        raise ValueError(f"Expected 1403 V6 rows, got meta={len(meta_1403)}, lbl={len(lbl_1403)}")

    lookup: dict[tuple, list[int]] = {}
    for j in range(len(meta_2739)):
        r = meta_2739.iloc[j]
        key = (
            str(r["cation"]).strip(),
            str(r["anion"]).strip(),
            str(r["refrigerant"]).strip(),
            round(float(r["T_K"]), 6),
            round(float(r["P_MPa"]), 6),
            round(float(lbl_2739[j]), 6),
        )
        lookup.setdefault(key, []).append(j)

    used: set[int] = set()
    mapped: list[int] = []
    for i in range(len(meta_1403)):
        r = meta_1403.iloc[i]
        key = (
            str(r["IL cation"]).strip(),
            str(r["IL anion"]).strip(),
            str(r["Refrigerant"]).strip(),
            round(float(r["T (K)"]), 6),
            round(float(r["P (MPa)"]), 6),
            round(float(lbl_1403[i]), 6),
        )
        candidates = [j for j in lookup.get(key, []) if j not in used]
        if not candidates:
            raise RuntimeError(f"Unmatched V6 row {i} ({r.get('sample_id', 'unknown')}) during 1403->2739 mapping")
        chosen = candidates[0]
        used.add(chosen)
        mapped.append(chosen)

    mapped_arr = np.asarray(mapped, dtype=np.int64)
    if len(mapped_arr) != 1403 or len(set(mapped_arr.tolist())) != 1403:
        raise RuntimeError("1403->2739 mapping failed 1:1 uniqueness assertion")
    return mapped_arr


def build_mapped_1403_loro_split(
    root: Path,
    target_ref: str,
    meta_2739: pd.DataFrame,
    mapped_1403_to_2739: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map V6 splits/HFC_loro_all/loro_<ref>.npz onto HFC-2739 indices and verify purity."""
    sp_path = root / "splits" / "HFC_loro_all" / f"loro_{target_ref}.npz"
    if not sp_path.is_file():
        raise FileNotFoundError(f"Missing V6 LORO split: {sp_path}")
    z = np.load(sp_path, allow_pickle=True)
    tr_v6 = z["train"].astype(np.int64)
    va_v6 = z["val"].astype(np.int64)
    te_v6 = z["test"].astype(np.int64)

    tr = mapped_1403_to_2739[tr_v6]
    va = mapped_1403_to_2739[va_v6]
    te = mapped_1403_to_2739[te_v6]

    _verify_disjoint_indices(tr, va, te, expected_total=1403)
    tr_refs = set(meta_2739.iloc[tr]["refrigerant"].astype(str))
    va_refs = set(meta_2739.iloc[va]["refrigerant"].astype(str))
    te_refs = set(meta_2739.iloc[te]["refrigerant"].astype(str))

    assert te_refs == {target_ref}, f"Test purity failed for {target_ref}: {te_refs}"
    assert target_ref not in tr_refs and target_ref not in va_refs, f"Target {target_ref} leaked into train/val"
    assert tr_refs.isdisjoint(va_refs), f"Val refrigerant leakage between train & val: {tr_refs & va_refs}"

    _verify_state_disjoint(meta_2739, tr, va, te, label=f"LORO-{target_ref}")
    return tr, va, te


def _build_clean_anion_ood_split(
    sp_path: Path,
    meta_2739: pd.DataFrame,
    label: str,
    val_anion_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not sp_path.is_file():
        raise FileNotFoundError(f"Missing {label} split: {sp_path}")
    z = np.load(sp_path, allow_pickle=True)
    orig_tr = z["train"].astype(np.int64)
    orig_va = z["val"].astype(np.int64)
    te = z["test"].astype(np.int64)

    pool = np.concatenate([orig_tr, orig_va])
    pool_anions = meta_2739.iloc[pool]["anion"].astype(str).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=val_anion_frac, random_state=seed)
    tr_pos, va_pos = next(gss.split(pool, groups=pool_anions))
    tr = pool[tr_pos]
    va = pool[va_pos]

    _verify_disjoint_indices(tr, va, te, expected_total=len(meta_2739))
    tr_a = set(meta_2739.iloc[tr]["anion"].astype(str))
    va_a = set(meta_2739.iloc[va]["anion"].astype(str))
    te_a = set(meta_2739.iloc[te]["anion"].astype(str))
    assert tr_a.isdisjoint(te_a) and va_a.isdisjoint(te_a), f"{label}: test anion family leaked into train/val"
    assert tr_a.isdisjoint(va_a), f"Train/val anion overlap in {label}: {tr_a & va_a}"
    _verify_state_disjoint(meta_2739, tr, va, te, label=label)
    return tr, va, te


def build_clean_b1_split(
    root: Path,
    meta_2739: pd.DataFrame,
    val_anion_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserve exact 513 Fam-2 test rows and re-split train+val with anion-disjoint GroupShuffleSplit."""
    return _build_clean_anion_ood_split(
        root / "splits_anion_ood" / "split_B1_Fam2_Fluorosulfonate.npz",
        meta_2739,
        label="Clean-B1",
        val_anion_frac=val_anion_frac,
        seed=seed,
    )


def build_clean_b2_split(
    root: Path,
    meta_2739: pd.DataFrame,
    val_anion_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserve exact 598 Fam-3 test rows and re-split train+val with anion-disjoint GroupShuffleSplit."""
    return _build_clean_anion_ood_split(
        root / "splits_anion_ood" / "split_B2_Fam3_InorganicFluoride.npz",
        meta_2739,
        label="Clean-B2",
        val_anion_frac=val_anion_frac,
        seed=seed,
    )


PHOSPHONIUM_CATIONS = ("[P66614]", "[P44414]", "[P4441]", "[P4442]")


def build_clean_c1_split(
    meta_2739: pd.DataFrame,
    val_cation_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Hold out all 4 phosphonium cations ([P66614], [P44414], [P4441], [P4442], 384 rows total)
    as the Cation-OOD test set, and split the remaining 13 N-based cations (2,355 rows) with
    GroupShuffleSplit(groups=cation) so train/val/test have strictly disjoint cations.
    """
    cations = meta_2739["cation"].astype(str).to_numpy()
    is_p = np.isin(cations, PHOSPHONIUM_CATIONS)
    te = np.where(is_p)[0].astype(np.int64)
    pool = np.where(~is_p)[0].astype(np.int64)
    assert len(te) == 384, f"Expected 384 phosphonium rows in Clean-C1, got {len(te)}"

    gss = GroupShuffleSplit(n_splits=1, test_size=val_cation_frac, random_state=seed)
    tr_pos, va_pos = next(gss.split(pool, groups=cations[pool]))
    tr = pool[tr_pos]
    va = pool[va_pos]

    _verify_disjoint_indices(tr, va, te, expected_total=len(meta_2739))
    tr_c, va_c, te_c = set(cations[tr]), set(cations[va]), set(cations[te])
    assert tr_c.isdisjoint(te_c) and va_c.isdisjoint(te_c), "Clean-C1: test cation leaked into train/val"
    assert tr_c.isdisjoint(va_c), f"Train/val cation overlap in Clean-C1: {tr_c & va_c}"
    _verify_state_disjoint(meta_2739, tr, va, te, label="Clean-C1")
    return tr, va, te


def build_clean_l2_split(
    root: Path,
    meta_2739: pd.DataFrame,
    val_pair_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preserve exact 374 L2 test rows and re-split train+val with (cation, anion) pair-disjoint GroupShuffleSplit."""
    sp_path = root / "splits" / "L2_controlled_composite.npz"
    if not sp_path.is_file():
        raise FileNotFoundError(f"Missing L2 split: {sp_path}")
    z = np.load(sp_path, allow_pickle=True)
    orig_tr = z["train"].astype(np.int64)
    orig_va = z["val"].astype(np.int64)
    te = z["test"].astype(np.int64)

    pool = np.concatenate([orig_tr, orig_va])
    pool_pairs = (
        meta_2739.iloc[pool]["cation"].astype(str) + "||" + meta_2739.iloc[pool]["anion"].astype(str)
    ).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=val_pair_frac, random_state=seed)
    tr_pos, va_pos = next(gss.split(pool, groups=pool_pairs))
    tr = pool[tr_pos]
    va = pool[va_pos]

    _verify_disjoint_indices(tr, va, te, expected_total=len(meta_2739))
    tr_p = set(zip(meta_2739.iloc[tr]["cation"].astype(str), meta_2739.iloc[tr]["anion"].astype(str)))
    va_p = set(zip(meta_2739.iloc[va]["cation"].astype(str), meta_2739.iloc[va]["anion"].astype(str)))
    te_p = set(zip(meta_2739.iloc[te]["cation"].astype(str), meta_2739.iloc[te]["anion"].astype(str)))
    assert tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p), "Clean-L2: test IL pairs leaked into train/val"
    assert tr_p.isdisjoint(va_p), f"Train/val IL pair overlap in Clean-L2: {len(tr_p & va_p)}"
    _verify_state_disjoint(meta_2739, tr, va, te, label="Clean-L2")
    return tr, va, te


def build_2739_loro_split(
    target_ref: str,
    meta_2739: pd.DataFrame,
    val_ref_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 2,739 HFC LORO split with refrigerant-disjoint train/val early stopping."""
    refs = meta_2739["refrigerant"].astype(str).to_numpy()
    te = np.where(refs == target_ref)[0].astype(np.int64)
    pool = np.where(refs != target_ref)[0].astype(np.int64)
    assert len(te) > 0, f"No rows found for refrigerant '{target_ref}' in HFC-2739"

    gss = GroupShuffleSplit(n_splits=1, test_size=val_ref_frac, random_state=seed)
    tr_pos, va_pos = next(gss.split(pool, groups=refs[pool]))
    tr = pool[tr_pos]
    va = pool[va_pos]

    _verify_disjoint_indices(tr, va, te, expected_total=len(meta_2739))
    assert set(refs[tr]).isdisjoint(set(refs[va]))
    assert target_ref not in set(refs[tr]) and target_ref not in set(refs[va])
    _verify_state_disjoint(meta_2739, tr, va, te, label=f"LORO2739-{target_ref}")
    return tr, va, te


def build_all_hfc_split(
    meta_4444: pd.DataFrame,
    val_frac: float = 0.10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split HFC-2739 (Table S3) into train/val by (cation, anion, refrigerant) and return (tr, va, hfo_idx, stage2_idx)."""
    hfc_idx = np.where(meta_4444["sheet"].astype(str) == "Table S3. VLE HFCs")[0].astype(np.int64)
    hfo_idx = np.where(meta_4444["sheet"].astype(str) == "Table S4. VLE HFOs")[0].astype(np.int64)
    s2_idx = np.where(meta_4444["sheet"].astype(str) == "Table S5. VLE Other")[0].astype(np.int64)
    assert len(hfc_idx) == 2739 and len(hfo_idx) == 1106 and len(s2_idx) == 599

    groups = (
        meta_4444.iloc[hfc_idx]["cation"].astype(str)
        + "||" + meta_4444.iloc[hfc_idx]["anion"].astype(str)
        + "||" + meta_4444.iloc[hfc_idx]["refrigerant"].astype(str)
    ).to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_pos, va_pos = next(gss.split(hfc_idx, groups=groups))
    tr = hfc_idx[tr_pos]
    va = hfc_idx[va_pos]

    _verify_state_disjoint(meta_4444, tr, va, np.concatenate([hfo_idx, s2_idx]), label="All-HFC")
    return tr, va, hfo_idx, s2_idx


def _verify_disjoint_indices(tr: np.ndarray, va: np.ndarray, te: np.ndarray, expected_total: int) -> None:
    s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
    assert len(s_tr) == len(tr) and len(s_va) == len(va) and len(s_te) == len(te), "Duplicate indices inside split"
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te), "Index overlap across train/val/test"
    assert len(s_tr) + len(s_va) + len(s_te) == expected_total, (
        f"Expected total {expected_total}, got {len(s_tr)+len(s_va)+len(s_te)}"
    )


def _verify_state_disjoint(meta: pd.DataFrame, tr: np.ndarray, va: np.ndarray, te: np.ndarray, label: str) -> None:
    all_keys = exact_state_keys_from_meta(meta)
    k_tr = {all_keys[i] for i in tr}
    k_va = {all_keys[i] for i in va}
    k_te = {all_keys[i] for i in te}
    assert k_tr.isdisjoint(k_va), f"{label}: exact physical-state overlap between train and val"
    assert k_tr.isdisjoint(k_te), f"{label}: exact physical-state overlap between train and test"
    assert k_va.isdisjoint(k_te), f"{label}: exact physical-state overlap between val and test"


def _build_mol_tensors(mol_raw, target_edge_dim: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(mol_raw, (list, tuple)) or len(mol_raw) != 3:
        raise ValueError(f"Expected 3-tuple molecular graph (x, edge_index, edge_attr), got len={len(mol_raw)}")
    x_arr = np.asarray(mol_raw[0], dtype=np.int64)
    if x_arr.ndim != 2 or x_arr.shape[1] != 7:
        raise ValueError(f"Expected node feature shape (N, 7), got {x_arr.shape}")
    x = torch.from_numpy(np.ascontiguousarray(x_arr))

    if len(mol_raw[2]) == 0:
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        edge_attr = torch.zeros((1, target_edge_dim), dtype=torch.long)
    else:
        ei_arr = np.asarray(mol_raw[1], dtype=np.int64)
        ea_arr = np.asarray(mol_raw[2], dtype=np.int64)
        if ea_arr.ndim != 2 or ea_arr.shape[1] not in (3, 4):
            raise ValueError(f"Expected edge_attr shape (E, 3 or 4), got {ea_arr.shape}")
        edge_index = torch.from_numpy(np.ascontiguousarray(ei_arr))
        raw_attr = torch.from_numpy(np.ascontiguousarray(ea_arr))
        if target_edge_dim == 4 and raw_attr.size(1) == 3:
            zero_stereo = torch.zeros((raw_attr.size(0), 1), dtype=torch.long)
            edge_attr = torch.cat([raw_attr, zero_stereo], dim=1)
        else:
            edge_attr = raw_attr
    return x, edge_index, edge_attr


class DecoupledTriDatasetV7Plus(Dataset):
    """Pre-cached decoupled tri-graph dataset with layout assertions and V6-aligned feature modes."""

    def __init__(
        self,
        raw_data: np.ndarray,
        raw_label: np.ndarray,
        indices: Sequence[int] | np.ndarray,
        feature_mode: str = "mreduced_12",
        edge_dim: int = 4,
        mol_cache: dict | None = None,
    ):
        super().__init__()
        if feature_mode not in FEATURE_MODES:
            raise ValueError(f"Unknown feature_mode='{feature_mode}'; supported={list(FEATURE_MODES)}")
        self.feature_mode = feature_mode
        self.state_indices, self.desc_indices = FEATURE_MODES[feature_mode]
        self.state_dim = len(self.state_indices)
        self.desc_dim = len(self.desc_indices)
        self.edge_dim = int(edge_dim)

        idx_arr = np.asarray(indices, dtype=np.int64)
        self.data = raw_data[idx_arr]
        self.labels = torch.tensor(np.asarray(raw_label[idx_arr], dtype=np.float32).reshape(-1))
        self.length = len(self.labels)

        # Validate layout and finiteness across selected columns
        check_cols = sorted(set(self.state_indices + self.desc_indices + [FEATURE_SCHEMA["P"], FEATURE_SCHEMA["Pr"]]))
        for r in self.data:
            if len(r) != 22:
                raise ValueError(f"Expected 22-column V7 schema row, got {len(r)}")
        for col in check_cols:
            vals = np.asarray([float(r[col]) for r in self.data], dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite values found in feature column {col}")

        # Pre-extract scalar arrays & raw pressures
        self.state_raw = np.asarray(
            [[float(r[c]) for c in self.state_indices] for r in self.data], dtype=np.float32
        )
        if self.desc_dim > 0:
            self.desc_raw = np.asarray(
                [[float(r[c]) for c in self.desc_indices] for r in self.data], dtype=np.float32
            )
        else:
            self.desc_raw = np.zeros((self.length, 0), dtype=np.float32)

        self.p_raw = torch.tensor([float(r[FEATURE_SCHEMA["P"]]) for r in self.data], dtype=torch.float32)
        self.pr_raw = torch.tensor([float(r[FEATURE_SCHEMA["Pr"]]) for r in self.data], dtype=torch.float32)

        # Deduplicate & pre-cache molecular graphs to eliminate CPU bottleneck per epoch
        cache = mol_cache if mol_cache is not None else {}
        self._cat_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._ani_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._ref_tensors: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for r in self.data:
            for k, target_list in ((0, self._cat_tensors), (1, self._ani_tensors), (2, self._ref_tensors)):
                mol_raw = r[k]
                sig = (
                    np.asarray(mol_raw[0], dtype=np.int64).tobytes(),
                    np.asarray(mol_raw[1], dtype=np.int64).tobytes() if len(mol_raw[2]) > 0 else b"",
                    np.asarray(mol_raw[2], dtype=np.int64).tobytes() if len(mol_raw[2]) > 0 else b"",
                )
                if sig not in cache:
                    cache[sig] = _build_mol_tensors(mol_raw, target_edge_dim=self.edge_dim)
                target_list.append(cache[sig])

        self.state_scaled = torch.from_numpy(self.state_raw.copy())
        self.desc_scaled = torch.from_numpy(self.desc_raw.copy())
        self.scalers_dict: dict | None = None

    def fit_scalers(self, save_path: str | Path | None = None) -> dict:
        """Fit StandardScalers strictly on this training dataset instance."""
        sc_state = StandardScaler().fit(self.state_raw)
        state_mean = sc_state.mean_.astype(np.float32)
        state_scale = np.maximum(sc_state.scale_.astype(np.float32), 1e-8)

        if self.desc_dim > 0:
            sc_desc = StandardScaler().fit(self.desc_raw)
            desc_mean = sc_desc.mean_.astype(np.float32)
            desc_scale = np.maximum(sc_desc.scale_.astype(np.float32), 1e-8)
        else:
            desc_mean = np.zeros((0,), dtype=np.float32)
            desc_scale = np.ones((0,), dtype=np.float32)

        scalers = {
            "feature_mode": self.feature_mode,
            "state_indices": self.state_indices,
            "desc_indices": self.desc_indices,
            "state_mean": state_mean,
            "state_scale": state_scale,
            "desc_mean": desc_mean,
            "desc_scale": desc_scale,
        }
        self.apply_scalers(scalers)
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(scalers, str(save_path))
        return scalers

    def apply_scalers(self, scalers: dict | str | Path) -> None:
        if isinstance(scalers, (str, Path)):
            scalers = joblib.load(str(scalers))
        if scalers["feature_mode"] != self.feature_mode:
            raise ValueError(f"Scaler feature_mode {scalers['feature_mode']} != dataset {self.feature_mode}")
        self.scalers_dict = scalers
        self.state_scaled = torch.from_numpy((self.state_raw - scalers["state_mean"]) / scalers["state_scale"])
        if self.desc_dim > 0:
            self.desc_scaled = torch.from_numpy((self.desc_raw - scalers["desc_mean"]) / scalers["desc_scale"])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict:
        cx, cei, cea = self._cat_tensors[idx]
        ax, aei, aea = self._ani_tensors[idx]
        rx, rei, rea = self._ref_tensors[idx]
        return {
            "cat": Data(x=cx, edge_index=cei, edge_attr=cea),
            "ani": Data(x=ax, edge_index=aei, edge_attr=aea),
            "ref": Data(x=rx, edge_index=rei, edge_attr=rea),
            "state": self.state_scaled[idx],
            "desc": self.desc_scaled[idx],
            "p_raw": self.p_raw[idx],
            "pr_raw": self.pr_raw[idx],
            "label": self.labels[idx],
        }


def collate_v7_plus(batch_list: list[dict]) -> dict:
    return {
        "cat": Batch.from_data_list([item["cat"] for item in batch_list]),
        "ani": Batch.from_data_list([item["ani"] for item in batch_list]),
        "ref": Batch.from_data_list([item["ref"] for item in batch_list]),
        "state": torch.stack([item["state"] for item in batch_list], dim=0),
        "desc": torch.stack([item["desc"] for item in batch_list], dim=0),
        "p_raw": torch.stack([item["p_raw"] for item in batch_list], dim=0),
        "pr_raw": torch.stack([item["pr_raw"] for item in batch_list], dim=0),
        "label": torch.stack([item["label"] for item in batch_list], dim=0),
    }


def get_v7_plus_dataloader(
    dataset: DecoupledTriDatasetV7Plus,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_v7_plus,
        drop_last=drop_last,
    )
