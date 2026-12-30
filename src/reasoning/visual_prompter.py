from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.core.schema import SampleRecord


def create_visual_prompt_image(
    record: SampleRecord,
    out_dir: str = "./cache/visual_prompts",
    include_ground_truth: bool = False,
) -> Path:
    """
    Build a side-by-side Visual Prompt card for VLM inspection:
      - Left panel: Raw B-mode ultrasound image.
      - Right panel: Auto-contrasted ultrasound view (+ ground-truth contour ONLY on validation error analysis).
      - Top banner: CV model prediction & uncertainty (NO ground-truth leakage on unlabeled pool!).
    """
    out_path = Path(out_dir)
    mode_tag = "val_err" if include_ground_truth else "cand"
    out_path.mkdir(parents=True, exist_ok=True)
    card_file = out_path / f"{record.sample_id}_{mode_tag}.jpg"

    raw_img = Image.open(record.image_path).convert("RGB").resize((320, 320))
    enhanced = ImageOps.autocontrast(raw_img, cutoff=2)

    if include_ground_truth and record.mask_path and Path(record.mask_path).exists():
        mask = Image.open(record.mask_path).convert("L").resize((320, 320))
        mask_np = np.array(mask) > 127
        if mask_np.any():
            ys, xs = np.where(mask_np)
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            draw_enh = ImageDraw.Draw(enhanced)
            draw_enh.rectangle(bbox, outline=(0, 255, 128), width=3)

    banner_h = 54
    canvas = Image.new("RGB", (650, 320 + banner_h), color=(22, 27, 34))
    canvas.paste(raw_img, (0, banner_h))
    canvas.paste(enhanced, (330, banner_h))

    draw = ImageDraw.Draw(canvas)
    pred_str = "Malignant" if record.pred_label == 1 else "Benign"
    conf = record.pred_prob if record.pred_label == 1 else (1.0 - record.pred_prob)

    line1 = f"ID: {record.sample_id} | Device: {record.metadata.get('device', 'N/A')}"
    if include_ground_truth:
        gt_str = record.label_name.capitalize()
        birads = record.metadata.get("birads", "?")
        line2 = f"CV Pred: {pred_str} ({conf:.2f}) | Entropy: {record.cv_uncertainty:.2f} | GT: {gt_str} (BI-RADS {birads})"
    else:
        line2 = f"CV Pred: {pred_str} ({conf:.2f}) | Pred Malignant Prob: {record.pred_prob:.2f} | Entropy: {record.cv_uncertainty:.2f}"

    draw.text((10, 8), line1, fill=(220, 230, 242))
    draw.text((10, 28), line2, fill=(255, 208, 102))

    canvas.save(card_file, quality=90)
    return card_file


def compute_intrinsic_image_signals(image_path: str) -> dict:
    """Compute lightweight objective ultrasound image quality indicators (contrast, dark shadow ratio, sharpness)."""
    gray = np.array(Image.open(image_path).convert("L").resize((224, 224)), dtype=np.float32) / 255.0
    contrast = float(np.std(gray))
    dark_ratio = float(np.mean(gray < 0.12))
    bright_clip = float(np.mean(gray > 0.96))
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    edge_energy = float(gx + gy)
    return {
        "contrast": round(contrast, 4),
        "dark_shadow_ratio": round(dark_ratio, 4),
        "bright_saturation_ratio": round(bright_clip, 4),
        "edge_energy": round(edge_energy, 4),
    }
