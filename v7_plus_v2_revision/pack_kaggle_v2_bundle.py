"""
pack_kaggle_v2_bundle.py — Build Self-Contained V7_Plus_V2_Kaggle_Pack.zip
===========================================================================
Packages ONLY the minimal required scripts, datasets, and splits so the bundle
uploads cleanly to Kaggle Datasets and runs out-of-the-box with zero missing files.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V7_DIR = ROOT / "v7_plus_experiment"
OUT_ZIP = HERE / "V7_Plus_V2_Kaggle_Pack.zip"


def _add_file(zf: zipfile.ZipFile, src: Path, arc: str) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Required file missing: {src}")
    zf.write(src, arcname=arc)


def _add_dir(zf: zipfile.ZipFile, src_dir: Path, arc_prefix: str) -> int:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Required directory missing: {src_dir}")
    cnt = 0
    for f in sorted(src_dir.rglob("*")):
        if f.is_file():
            rel = f.relative_to(src_dir).as_posix()
            zf.write(f, arcname=f"{arc_prefix}/{rel}")
            cnt += 1
    return cnt


def main() -> None:
    n_files = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Core scripts
        for src, arc in [
            (HERE / "model_v7_plus_v2.py", "model_v7_plus_v2.py"),
            (HERE / "run_v2_kaggle.py", "run_v2_kaggle.py"),
            (HERE / "run_cluster_bootstrap_revision.py", "run_cluster_bootstrap_revision.py"),
            (V7_DIR / "Dataset_v7_plus.py", "Dataset_v7_plus.py"),
            (V7_DIR / "v6_1403_to_2739_mapping.json", "v6_1403_to_2739_mapping.json"),
        ]:
            _add_file(zf, src, arc)
            n_files += 1

        # 2. Datasets (exact arrays + metadata used by all splits)
        for src, arc in [
            (ROOT / "processed_tri_data_hfc2739" / "data.npy", "processed_tri_data_hfc2739/data.npy"),
            (ROOT / "processed_tri_data_hfc2739" / "label.npy", "processed_tri_data_hfc2739/label.npy"),
            (ROOT / "processed_tri_data_hfc2739" / "meta_info.csv", "processed_tri_data_hfc2739/meta_info.csv"),
            (ROOT / "datasets" / "full_4444_v7" / "data.npy", "datasets/full_4444_v7/data.npy"),
            (ROOT / "datasets" / "full_4444_v7" / "label.npy", "datasets/full_4444_v7/label.npy"),
            (ROOT / "datasets" / "full_4444_v7" / "meta_info.csv", "datasets/full_4444_v7/meta_info.csv"),
        ]:
            _add_file(zf, src, arc)
            n_files += 1

        # 3. Splits (exact frozen LORO / B1 / B2 / L2 npz files)
        n_files += _add_dir(zf, ROOT / "splits" / "HFC_loro_all", "splits/HFC_loro_all")
        _add_file(zf, ROOT / "splits" / "L2_controlled_composite.npz", "splits/L2_controlled_composite.npz")
        n_files += 1
        _add_file(zf, ROOT / "splits_anion_ood" / "split_B1_Fam2_Fluorosulfonate.npz", "splits_anion_ood/split_B1_Fam2_Fluorosulfonate.npz")
        _add_file(zf, ROOT / "splits_anion_ood" / "split_B2_Fam3_InorganicFluoride.npz", "splits_anion_ood/split_B2_Fam3_InorganicFluoride.npz")
        n_files += 2

    sz_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Packed {n_files} files into {OUT_ZIP} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
