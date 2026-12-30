import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.data.bus_bra import (
    create_patient_level_splits,
    download_bus_bra,
    load_bus_bra_records,
)
from src.models.classifier import UltrasoundClassifier
from src.reasoning.vlm_critic import VLMCriticEngine
from src.selectors.selectors import (
    RandomSelector,
    ReasoningDrivenSelector,
    UncertaintySelector,
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_learning_curves(df: pd.DataFrame, out_png: Path) -> None:
    """Render publication-clean 2-panel Active Learning curve (AUC-ROC & Macro-F1)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    styles = {
        "random": {"label": "Random Sampling", "color": "#7f8c8d", "marker": "o", "ls": "--"},
        "uncertainty": {"label": "Uncertainty (Entropy)", "color": "#e67e22", "marker": "s", "ls": "-."},
        "reasoning": {"label": "VLM Reasoning-driven (Ours)", "color": "#1f77b4", "marker": "D", "ls": "-"},
    }

    for metric_idx, (col, title) in enumerate([
        ("auc_roc", "Test AUC-ROC vs. Labeled Budget"),
        ("macro_f1", "Test Macro-F1 vs. Labeled Budget"),
    ]):
        ax = axes[metric_idx]
        for method in df["method"].unique():
            sub = df[df["method"] == method].sort_values("num_labeled")
            st = styles.get(method, {"label": method, "color": "#2c3e50", "marker": "o", "ls": "-"})
            ax.plot(
                sub["num_labeled"],
                sub[col],
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=2.2,
                markersize=6.5,
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of Labeled Ultrasound Images", fontsize=10.5)
        ax.set_ylabel(col.upper(), fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(frameon=True, fontsize=9.5)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def write_markdown_summary(
    df: pd.DataFrame,
    reasoning_audit: Dict[str, Any],
    split_stats: Dict[str, int],
    out_md: Path,
) -> None:
    """Auto-generate a ready-to-paste Markdown summary table & VLM qualitative case analysis."""
    lines = [
        "# Week 1 Experimental Results — BUS-BRA Breast Ultrasound Active Learning",
        "",
        "## 1. Patient-Level Dataset Split (Zero Patient Leakage Verified)",
        f"- **Train Pool:** `{split_stats['train_pool']}` images (Initial Seed $D_0$: `{split_stats['initial_seed']}`, Unlabeled Pool: `{split_stats['initial_unlabeled']}`)",
        f"- **Validation Set:** `{split_stats['val']}` images",
        f"- **Test Set:** `{split_stats['test']}` images",
        "",
        "## 2. Quantitative Active Learning Benchmark (Held-out Test Set)",
        "",
        "| Method | Round | Labeled Images | Test AUC-ROC | Test Macro-F1 | Balanced Acc | Malignant Sensitivity | Specificity |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in df.sort_values(["method", "round"]).iterrows():
        lines.append(
            f"| `{row['method']}` | {int(row['round'])} | {int(row['num_labeled'])} | "
            f"**{row['auc_roc']:.4f}** | {row['macro_f1']:.4f} | {row['balanced_acc']:.4f} | "
            f"{row['sensitivity_malignant']:.4f} | {row['specificity_benign']:.4f} |"
        )

    # Compute AULC summary
    lines.extend(["", "## 3. Area Under Learning Curve (AULC Summary)", ""])
    def _trapz(y_arr: np.ndarray, x_arr: np.ndarray) -> float:
        if hasattr(np, "trapezoid"):
            return float(np.trapezoid(y_arr, x_arr))
        return float(np.trapz(y_arr, x_arr))

    for method in df["method"].unique():
        sub = df[df["method"] == method].sort_values("num_labeled")
        if len(sub) > 1:
            x = sub["num_labeled"].to_numpy(dtype=float)
            span = max(1.0, x[-1] - x[0])
            aulc_auc = _trapz(sub["auc_roc"].to_numpy(dtype=float), x) / span
            aulc_f1 = _trapz(sub["macro_f1"].to_numpy(dtype=float), x) / span
        else:
            aulc_auc = float(sub["auc_roc"].iloc[0])
            aulc_f1 = float(sub["macro_f1"].iloc[0])
        lines.append(f"- **`{method}`**: Mean-Normalized AULC (AUC-ROC) = `{aulc_auc:.4f}` | AULC (Macro-F1) = `{aulc_f1:.4f}`")

    # Add discovered taxonomy & qualitative examples from Round 1
    r1_info = reasoning_audit.get("round_1", {})
    tax = r1_info.get("taxonomy", [])
    if tax:
        lines.extend(["", "## 4. Discovered Failure Mode Taxonomy (Round 1 Validation Error Profiling)", ""])
        for m in tax:
            lines.append(
                f"- **{m['mode_id']} — {m['name']}** *(Severity: {m['severity_weight']:.2f})*: {m['description']}"
            )

    cand_logs = list(r1_info.get("candidates", {}).values())
    if cand_logs:
        selected_ex = sorted(
            [c for c in cand_logs if c.get("selected")],
            key=lambda x: x.get("u_al_score", 0.0),
            reverse=True,
        )[:3]
        rejected_ex = sorted(
            [c for c in cand_logs if not c.get("selected") and c.get("uncertainty_nature") == "aleatoric"],
            key=lambda x: x.get("cv_uncertainty", 0.0),
            reverse=True,
        )[:2]

        lines.extend(["", "## 5. Qualitative VLM Chain-of-Thought Examples (Round 1)", ""])
        for ex in selected_ex:
            lines.append(
                f"- **[SELECTED] `{ex['sample_id']}`** (BI-RADS `{ex.get('birads')}`, True=`{ex.get('ground_truth_for_posthoc_audit')}`, "
                f"CV Entropy=`{ex['cv_uncertainty']:.2f}`, VLM Quality=`{ex['image_quality']:.2f}`, "
                f"Epistemic=`{ex['epistemic_value']:.2f}`, Final $U_{{AL}}$=`{ex['u_al_score']:.3f}`): *{ex.get('rationale', '')}*"
            )
        for ex in rejected_ex:
            lines.append(
                f"- **[FILTERED ALEATORIC NOISE] `{ex['sample_id']}`** (High CV Entropy=`{ex['cv_uncertainty']:.2f}`, "
                f"VLM Quality=`{ex['image_quality']:.2f}`, Final $U_{{AL}}$=`{ex['u_al_score']:.3f}`): *{ex.get('rationale', '')}*"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(
    config_path: str = "configs/bus_bra_week1.yaml",
    override_backend: Optional[str] = None,
    output_dir: str = "results/week1",
) -> pd.DataFrame:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dataset loading & strict patient-level split
    ds_cfg = cfg["dataset"]
    al_cfg = cfg["active_learning"]
    cv_cfg = cfg["cv_model"]
    vlm_cfg = cfg["vlm_reasoning"]
    backend = override_backend or vlm_cfg["backend"]

    dataset_root = download_bus_bra(ds_cfg["root_dir"], url=ds_cfg.get("zenodo_url", ""))
    all_records = load_bus_bra_records(dataset_root)
    id_to_record = {r.sample_id: r for r in all_records}

    split_json = out_dir / f"patient_splits_seed{seed}.json"
    splits = create_patient_level_splits(
        records=all_records,
        train_pool_ratio=float(ds_cfg["train_pool_ratio"]),
        val_ratio=float(ds_cfg["val_ratio"]),
        test_ratio=float(ds_cfg["test_ratio"]),
        initial_seed_size=int(al_cfg["initial_seed_size"]),
        seed=seed,
        save_json_path=str(split_json),
    )

    split_stats = {k: len(v) for k, v in splits.items()}
    print(f"[Split Verified] Zero patient leakage! Counts: {split_stats}")

    val_records = [copy.deepcopy(id_to_record[sid]) for sid in splits["val"]]
    test_records = [copy.deepcopy(id_to_record[sid]) for sid in splits["test"]]

    # 2. Train Round 0 Initial Seed Model ONCE (shared identical starting point across all methods)
    print(f"\n[Round 0] Training shared initial seed model on {len(splits['initial_seed'])} images ...")
    set_global_seed(seed)
    clf = UltrasoundClassifier(
        backbone=cv_cfg["backbone"],
        pretrained=bool(cv_cfg["pretrained"]),
        image_size=int(ds_cfg["image_size"]),
        batch_size=int(cv_cfg["batch_size"]),
        lr=float(cv_cfg["lr"]),
        weight_decay=float(cv_cfg["weight_decay"]),
    )
    seed_records_0 = [copy.deepcopy(id_to_record[sid]) for sid in splits["initial_seed"]]
    clf.fit(seed_records_0, val_records, epochs=int(cv_cfg["epochs_per_round"]))
    round0_state = clf.clone_state()
    r0_test_metrics, _ = clf.evaluate(test_records)
    print(f"[Round 0 Test] {r0_test_metrics}")

    # 3. Initialize VLM Critic Engine (with persistent JSONL Cache)
    vlm_engine = VLMCriticEngine(
        backend=backend,
        cache_path=vlm_cfg["cache_path"],
        qwen_model_id=vlm_cfg.get("qwen_model_id", "Qwen/Qwen2.5-VL-3B-Instruct"),
        gemini_model_id=vlm_cfg.get("gemini_model_id", "gemini-2.5-flash"),
    )

    methods: List[str] = al_cfg["methods"]
    budget = int(al_cfg["budget_per_round"])
    num_rounds = int(al_cfg["num_rounds"])
    weights = vlm_cfg["weights"]

    all_rows: List[Dict[str, Any]] = []
    reasoning_audit: Dict[str, Any] = {}

    for method in methods:
        print(f"\n{'=' * 68}\nRunning Active Learning Loop | Method: {method.upper()}\n{'=' * 68}")
        labeled_ids = list(splits["initial_seed"])
        unlabeled_ids = list(splits["initial_unlabeled"])

        # Log shared Round 0 metrics
        all_rows.append({
            "method": method,
            "round": 0,
            "num_labeled": len(labeled_ids),
            **r0_test_metrics,
        })

        clf.load_state(round0_state)
        rng_selector = RandomSelector(seed=seed)
        unc_selector = UncertaintySelector()
        reas_selector = ReasoningDrivenSelector(
            vlm_engine=vlm_engine,
            alpha=float(weights["alpha_cv_uncertainty"]),
            beta=float(weights["beta_epistemic_value"]),
            gamma=float(weights["gamma_failure_match"]),
            coarse_multiplier=int(vlm_cfg.get("coarse_multiplier", 3)),
            use_kcenter_diversity=bool(vlm_cfg.get("use_kcenter_diversity", True)),
            diversity_pool_factor=float(vlm_cfg.get("diversity_pool_factor", 1.6)),
        )

        for r_idx in range(1, num_rounds + 1):
            if not unlabeled_ids:
                break

            unlabeled_recs = [copy.deepcopy(id_to_record[sid]) for sid in unlabeled_ids]
            labeled_recs = [copy.deepcopy(id_to_record[sid]) for sid in labeled_ids]

            # Infer current CV model predictions & embeddings
            unlabeled_emb = clf.infer_records(unlabeled_recs)
            val_emb = clf.infer_records(val_records)

            if method == "random":
                acquired_ids = rng_selector.select(unlabeled_recs, budget=budget)
            elif method == "uncertainty":
                acquired_ids = unc_selector.select(unlabeled_recs, budget=budget)
            elif method == "reasoning":
                labeled_emb = clf.infer_records(labeled_recs)
                acquired_ids, taxonomy, cand_logs = reas_selector.select(
                    unlabeled_records=unlabeled_recs,
                    unlabeled_embeddings=unlabeled_emb,
                    labeled_embeddings=labeled_emb,
                    val_records=val_records,
                    val_embeddings=val_emb,
                    budget=budget,
                    round_idx=r_idx,
                )
                reasoning_audit[f"round_{r_idx}"] = {
                    "selected_ids": acquired_ids,
                    "taxonomy": [m.to_dict() for m in taxonomy],
                    "candidates": cand_logs,
                }
            else:
                raise ValueError(f"Unknown selection method: {method}")

            acquired_set = set(acquired_ids)
            labeled_ids.extend(acquired_ids)
            unlabeled_ids = [sid for sid in unlabeled_ids if sid not in acquired_set]

            # Retrain CV model cleanly on updated labeled pool
            set_global_seed(seed + r_idx)
            clf.reset_fresh_pretrained()
            updated_train_recs = [copy.deepcopy(id_to_record[sid]) for sid in labeled_ids]
            clf.fit(updated_train_recs, val_records, epochs=int(cv_cfg["epochs_per_round"]))
            test_metrics, _ = clf.evaluate(test_records)

            print(f"[{method.upper()} | Round {r_idx} | Labeled={len(labeled_ids)}] Test: {test_metrics}")
            all_rows.append({
                "method": method,
                "round": r_idx,
                "num_labeled": len(labeled_ids),
                **test_metrics,
            })

    df_results = pd.DataFrame(all_rows)
    csv_path = out_dir / "week1_metrics.csv"
    df_results.to_csv(csv_path, index=False)

    audit_path = out_dir / "week1_reasoning_logs.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(reasoning_audit, f, indent=2, ensure_ascii=False)

    plot_path = out_dir / "week1_learning_curves.png"
    plot_learning_curves(df_results, plot_path)

    summary_md_path = out_dir / "week1_summary.md"
    write_markdown_summary(df_results, reasoning_audit, split_stats, summary_md_path)

    print(f"\n[DONE] All Week 1 artifacts saved to: {out_dir.resolve()}")
    return df_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 1 BUS-BRA Reasoning-driven Data Selection POC")
    parser.add_argument("--config", type=str, default="configs/bus_bra_week1.yaml")
    parser.add_argument("--vlm-backend", type=str, default=None, help="Override VLM backend: qwen_local | gemini | heuristic_mock")
    parser.add_argument("--output-dir", type=str, default="results/week1")
    args = parser.parse_args()

    run_experiment(
        config_path=args.config,
        override_backend=args.vlm_backend,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
