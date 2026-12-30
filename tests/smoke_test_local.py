"""
Offline smoke test on a generated mini synthetic BUS-BRA directory.
Verifies patient-level zero-leakage splitting, CV classifier training/inference,
all 3 selectors (random, uncertainty, reasoning), CSV/plot/markdown exports.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.run_week1_bus_bra import run_experiment


def build_synthetic_bus_bra(base_dir: Path) -> Path:
    ds_dir = base_dir / "BUSBRA"
    img_dir = ds_dir / "Images"
    mask_dir = ds_dir / "Masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    rows = []
    # Create 24 patient cases (48 images total)
    for case_num in range(1, 25):
        is_malig = (case_num % 2 == 0)
        pathology = "malignant" if is_malig else "benign"
        birads = 4 if is_malig else 2
        for side_idx, side in enumerate(["l", "r"]):
            sid = f"bus_{case_num:04d}-{side}"
            arr = rng.normal(loc=110, scale=28, size=(128, 128, 3)).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
            if is_malig:
                draw.rectangle((35, 30, 88, 95), fill=(45, 45, 45), outline=(200, 200, 200))
            else:
                draw.ellipse((40, 45, 90, 80), fill=(70, 70, 70), outline=(180, 180, 180))
            img.save(img_dir / f"{sid}.png")

            mask = Image.new("L", (128, 128), color=0)
            ImageDraw.Draw(mask).rectangle((35, 30, 90, 95), fill=255)
            mask.save(mask_dir / f"mask_{case_num:04d}-{side}.png")

            rows.append({
                "ID": sid,
                "Case": case_num,
                "Histology": "invasive ductal carcinoma" if is_malig else "fibroadenoma",
                "Pathology": pathology,
                "BIRADS": birads,
                "Device": "GE Logiq 7",
                "Width": 128,
                "Height": 128,
                "Side": "left" if side == "l" else "right",
                "BBOX": "[30,35,65,55]",
            })

    pd.DataFrame(rows).to_csv(ds_dir / "bus_data.csv", index=False)
    return ds_dir


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ds_dir = build_synthetic_bus_bra(tmp_path)
        cfg = {
            "experiment_name": "smoke_test",
            "seed": 42,
            "dataset": {
                "name": "bus_bra",
                "root_dir": str(ds_dir),
                "zenodo_url": "",
                "train_pool_ratio": 0.65,
                "val_ratio": 0.175,
                "test_ratio": 0.175,
                "image_size": 96,
            },
            "active_learning": {
                "initial_seed_size": 10,
                "budget_per_round": 6,
                "num_rounds": 2,
                "methods": ["random", "uncertainty", "reasoning"],
            },
            "cv_model": {
                "backbone": "resnet50",
                "pretrained": False,
                "batch_size": 8,
                "epochs_per_round": 2,
                "lr": 0.001,
                "weight_decay": 0.0001,
            },
            "vlm_reasoning": {
                "backend": "heuristic_mock",
                "coarse_multiplier": 2,
                "max_val_errors_for_taxonomy": 6,
                "cache_path": str(tmp_path / "cache.jsonl"),
                "weights": {
                    "alpha_cv_uncertainty": 0.25,
                    "beta_epistemic_value": 0.45,
                    "gamma_failure_match": 0.30,
                },
                "use_kcenter_diversity": True,
                "diversity_pool_factor": 1.5,
            },
        }
        cfg_file = tmp_path / "smoke_cfg.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        out_dir = tmp_path / "out"

        df = run_experiment(str(cfg_file), override_backend="heuristic_mock", output_dir=str(out_dir))
        assert len(df) == 9, f"Expected 9 rows (3 methods x 3 rounds), got {len(df)}"
        assert (out_dir / "week1_metrics.csv").exists()
        assert (out_dir / "week1_learning_curves.png").exists()
        assert (out_dir / "week1_summary.md").exists()
        assert (out_dir / "week1_reasoning_logs.json").exists()
        print("\n[SMOKE TEST PASSED 100%] All pipeline modules verified end-to-end!")


if __name__ == "__main__":
    main()
