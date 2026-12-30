import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from src.core.schema import SampleRecord

ZENODO_BUSBRA_URL = "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"


def locate_bus_bra_root(root_dir: str) -> Optional[Path]:
    """Auto-discover the folder containing bus_data.csv and Images/ across local, Colab, or Kaggle paths."""
    candidates = [
        Path(root_dir),
        Path(root_dir) / "BUSBRA",
        Path("/kaggle/input/bus-bra-a-breast-ultrasound-dataset"),
        Path("/kaggle/input/bus-bra-a-breast-ultrasound-dataset/BUSBRA"),
        Path("/kaggle/input/busbra"),
        Path("/kaggle/input/busbra/BUSBRA"),
    ]
    for base in candidates:
        if base.exists():
            if (base / "bus_data.csv").exists():
                return base
            matches = list(base.rglob("bus_data.csv"))
            if matches:
                return matches[0].parent
    return None


def download_bus_bra(target_dir: str, url: str = ZENODO_BUSBRA_URL) -> Path:
    """Download and extract BUS-BRA from Zenodo if not already available."""
    found = locate_bus_bra_root(target_dir)
    if found is not None:
        print(f"[BUS-BRA] Found existing dataset at: {found}")
        return found

    target_path = Path(target_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = target_path.parent / "BUSBRA.zip"

    if not zip_path.exists():
        print(f"[BUS-BRA] Downloading from Zenodo ({url}) ...")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with zip_path.open("wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc="BUSBRA.zip"
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

    print(f"[BUS-BRA] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_path.parent)

    found = locate_bus_bra_root(target_dir)
    if found is None:
        raise FileNotFoundError(f"Could not locate bus_data.csv after extracting to {target_path.parent}")
    print(f"[BUS-BRA] Ready at: {found}")
    return found


def load_bus_bra_records(dataset_root: Path) -> List[SampleRecord]:
    """Parse bus_data.csv into standardized SampleRecord objects."""
    csv_path = dataset_root / "bus_data.csv"
    df = pd.read_csv(csv_path)

    # Normalize column names flexibly (handles minor casing differences)
    col_map = {c.strip().lower(): c for c in df.columns}
    id_col = col_map.get("id", "ID")
    case_col = col_map.get("case", "Case")
    path_col = col_map.get("pathology", "Pathology")
    birads_col = col_map.get("birads", "BIRADS")
    hist_col = col_map.get("histology", "Histology")
    dev_col = col_map.get("device", "Device")
    side_col = col_map.get("side", "Side")
    bbox_col = col_map.get("bbox", "BBOX")

    img_dir = dataset_root / "Images"
    mask_dir = dataset_root / "Masks"

    records: List[SampleRecord] = []
    for _, row in df.iterrows():
        sample_id = str(row[id_col]).strip()
        if sample_id.lower().endswith(".png"):
            sample_id = sample_id[:-4]

        img_path = img_dir / f"{sample_id}.png"
        if not img_path.exists():
            # Fallback search if extension differs
            alt = list(img_dir.glob(f"{sample_id}.*"))
            if not alt:
                continue
            img_path = alt[0]

        mask_name = sample_id.replace("bus_", "mask_") + ".png"
        mask_path = mask_dir / mask_name
        mask_str = str(mask_path) if mask_path.exists() else None

        pathology = str(row[path_col]).strip().lower()
        label = 1 if "malig" in pathology else 0
        label_name = "malignant" if label == 1 else "benign"

        case_id = str(row[case_col]).strip() if case_col in df.columns else sample_id.split("-")[0]

        metadata = {
            "birads": int(row[birads_col]) if birads_col in df.columns and pd.notna(row[birads_col]) else None,
            "histology": str(row[hist_col]).strip() if hist_col in df.columns and pd.notna(row[hist_col]) else "",
            "device": str(row[dev_col]).strip() if dev_col in df.columns and pd.notna(row[dev_col]) else "",
            "side": str(row[side_col]).strip() if side_col in df.columns and pd.notna(row[side_col]) else "",
            "bbox": str(row[bbox_col]).strip() if bbox_col in df.columns and pd.notna(row[bbox_col]) else "",
        }

        records.append(
            SampleRecord(
                sample_id=sample_id,
                case_id=case_id,
                image_path=str(img_path),
                mask_path=mask_str,
                label=label,
                label_name=label_name,
                metadata=metadata,
            )
        )

    if not records:
        raise RuntimeError(f"Loaded 0 valid image records from {csv_path}")
    return records


def create_patient_level_splits(
    records: List[SampleRecord],
    train_pool_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    initial_seed_size: int = 150,
    seed: int = 42,
    save_json_path: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    Split BUS-BRA strictly at the PATIENT (`case_id`) level to prevent data leakage.
    Verifies zero patient overlap across train_pool, val, and test splits.
    """
    assert abs(train_pool_ratio + val_ratio + test_ratio - 1.0) < 1e-5

    case_to_records: Dict[str, List[SampleRecord]] = {}
    for r in records:
        case_to_records.setdefault(r.case_id, []).append(r)

    unique_cases = sorted(case_to_records.keys())
    # Stratify patients by their worst pathology label (1 if any scan is malignant)
    case_labels = np.array([max(r.label for r in case_to_records[c]) for c in unique_cases])
    unique_cases_arr = np.array(unique_cases)

    sss1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
    )
    train_case_idx, temp_case_idx = next(sss1.split(unique_cases_arr, case_labels))

    train_cases = set(unique_cases_arr[train_case_idx])
    temp_cases_arr = unique_cases_arr[temp_case_idx]
    temp_labels = case_labels[temp_case_idx]

    relative_test_size = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=relative_test_size, random_state=seed + 1
    )
    val_idx, test_idx = next(sss2.split(temp_cases_arr, temp_labels))
    val_cases = set(temp_cases_arr[val_idx])
    test_cases = set(temp_cases_arr[test_idx])

    # Strict Zero-Leakage Assertions
    assert train_cases.isdisjoint(val_cases), "Patient leakage between train_pool and val!"
    assert train_cases.isdisjoint(test_cases), "Patient leakage between train_pool and test!"
    assert val_cases.isdisjoint(test_cases), "Patient leakage between val and test!"

    train_pool_records = [r for r in records if r.case_id in train_cases]
    val_records = [r for r in records if r.case_id in val_cases]
    test_records = [r for r in records if r.case_id in test_cases]

    # Select stratified initial seed D_0 from train_pool_records
    actual_seed_size = min(initial_seed_size, len(train_pool_records) - 2)
    pool_ids = np.array([r.sample_id for r in train_pool_records])
    pool_labels = np.array([r.label for r in train_pool_records])

    sss_seed = StratifiedShuffleSplit(
        n_splits=1, train_size=actual_seed_size, random_state=seed
    )
    seed_idx, unlabeled_idx = next(sss_seed.split(pool_ids, pool_labels))

    splits = {
        "train_pool": [r.sample_id for r in train_pool_records],
        "initial_seed": pool_ids[seed_idx].tolist(),
        "initial_unlabeled": pool_ids[unlabeled_idx].tolist(),
        "val": [r.sample_id for r in val_records],
        "test": [r.sample_id for r in test_records],
    }

    if save_json_path:
        out_p = Path(save_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

    return splits


class BUSBRAImageDataset:
    """Lightweight PyTorch-compatible Dataset for BUS-BRA ultrasound images."""

    def __init__(self, records: List[SampleRecord], transform=None) -> None:
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[object, int, str]:
        rec = self.records[idx]
        img = Image.open(rec.image_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, rec.label, rec.sample_id
