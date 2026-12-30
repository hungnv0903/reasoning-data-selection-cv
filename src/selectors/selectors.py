from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.schema import FailureMode, SampleRecord, VLMReasoningResult
from src.reasoning.vlm_critic import VLMCriticEngine


def k_center_greedy_select(
    candidate_embeddings: np.ndarray,
    labeled_embeddings: np.ndarray,
    budget: int,
    utility_weights: Optional[np.ndarray] = None,
) -> List[int]:
    """
    Utility-weighted K-Center Greedy selection in L2-normalized feature space
    to eliminate batch redundancy while prioritizing high-reasoning-utility samples.
    """
    n_cand = len(candidate_embeddings)
    if n_cand <= budget:
        return list(range(n_cand))

    if len(labeled_embeddings) > 0:
        # Cosine distance = 1 - cosine_similarity
        sim_to_labeled = candidate_embeddings @ labeled_embeddings.T
        min_dist = 1.0 - np.max(sim_to_labeled, axis=1)
    else:
        min_dist = np.ones(n_cand, dtype=np.float32)

    min_dist = np.clip(min_dist, 0.0, 2.0)
    weights = np.ones(n_cand, dtype=np.float32) if utility_weights is None else utility_weights

    selected: List[int] = []
    chosen_mask = np.zeros(n_cand, dtype=bool)

    for _ in range(budget):
        scores = np.where(chosen_mask, -1.0, min_dist * weights)
        best_idx = int(np.argmax(scores))
        selected.append(best_idx)
        chosen_mask[best_idx] = True

        # Update minimum distance to any selected center
        new_sim = candidate_embeddings @ candidate_embeddings[best_idx]
        new_dist = np.clip(1.0 - new_sim, 0.0, 2.0)
        min_dist = np.minimum(min_dist, new_dist)

    return selected


class RandomSelector:
    """Baseline 1: Uniform Random Sampling."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def select(self, unlabeled_records: List[SampleRecord], budget: int) -> List[str]:
        n = min(budget, len(unlabeled_records))
        chosen_idx = self.rng.choice(len(unlabeled_records), size=n, replace=False)
        return [unlabeled_records[int(i)].sample_id for i in chosen_idx]


class UncertaintySelector:
    """Baseline 2: Predictive Entropy Sampling."""

    def select(self, unlabeled_records: List[SampleRecord], budget: int) -> List[str]:
        n = min(budget, len(unlabeled_records))
        ranked = sorted(unlabeled_records, key=lambda r: r.cv_uncertainty, reverse=True)
        return [r.sample_id for r in ranked[:n]]


class ReasoningDrivenSelector:
    """
    Proposed Method (ReDS-CV Module 3):
    Combines VLM Error Profiling (Module 1), Coarse-to-Fine Structured VLM Reasoning (Module 2),
    Quality-Gated Epistemic Acquisition Scoring, and K-Center Greedy Diversity.
    """

    def __init__(
        self,
        vlm_engine: VLMCriticEngine,
        alpha: float = 0.25,
        beta: float = 0.45,
        gamma: float = 0.30,
        coarse_multiplier: int = 3,
        use_kcenter_diversity: bool = True,
        diversity_pool_factor: float = 1.6,
    ) -> None:
        self.vlm = vlm_engine
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.coarse_multiplier = coarse_multiplier
        self.use_kcenter_diversity = use_kcenter_diversity
        self.diversity_pool_factor = diversity_pool_factor

    def select(
        self,
        unlabeled_records: List[SampleRecord],
        unlabeled_embeddings: np.ndarray,
        labeled_embeddings: np.ndarray,
        val_records: List[SampleRecord],
        val_embeddings: np.ndarray,
        budget: int,
        round_idx: int,
    ) -> Tuple[List[str], List[FailureMode], Dict[str, Dict]]:
        n = min(budget, len(unlabeled_records))
        if len(unlabeled_records) <= n:
            return [r.sample_id for r in unlabeled_records], [], {}

        # Step 1: Discover semantic Failure Taxonomy F_t on Validation errors
        taxonomy = self.vlm.discover_failure_taxonomy(val_records, round_idx=round_idx)

        # Step 2a: Fast Coarse Screening (Uncertainty + Validation-Error Embedding Similarity)
        shortlist_m = min(len(unlabeled_records), max(n, self.coarse_multiplier * n))
        cand_indices = self.vlm.shortlist_candidates(
            unlabeled_records=unlabeled_records,
            unlabeled_embeddings=unlabeled_embeddings,
            val_records=val_records,
            val_embeddings=val_embeddings,
            shortlist_size=shortlist_m,
        )
        cand_records = [unlabeled_records[i] for i in cand_indices]
        cand_embeddings = unlabeled_embeddings[cand_indices]

        # Step 2b: Fine Structured VLM Reasoning on shortlisted candidates
        vlm_results: Dict[str, VLMReasoningResult] = self.vlm.reason_on_candidates(
            candidates=cand_records,
            taxonomy=taxonomy,
            round_idx=round_idx,
        )

        # Step 3: Compute Quality-Gated Acquisition Score U_AL(x_i)
        utilities = np.zeros(len(cand_records), dtype=np.float32)
        detailed_logs: Dict[str, Dict] = {}

        for idx, rec in enumerate(cand_records):
            res = vlm_results[rec.sample_id]
            u_al = res.image_quality * (
                self.alpha * rec.cv_uncertainty
                + self.beta * res.epistemic_value
                + self.gamma * res.failure_match_score
            )
            utilities[idx] = float(u_al)
            detailed_logs[rec.sample_id] = {
                "sample_id": rec.sample_id,
                "cv_pred_prob": round(rec.pred_prob, 4),
                "cv_uncertainty": round(rec.cv_uncertainty, 4),
                "u_al_score": round(float(u_al), 4),
                "ground_truth_for_posthoc_audit": rec.label_name,
                "birads": rec.metadata.get("birads"),
                **res.to_dict(),
            }

        # Step 4: Diversity-regularized batch selection
        if self.use_kcenter_diversity and len(cand_records) > n:
            top_pool_k = min(len(cand_records), max(n, int(round(self.diversity_pool_factor * n))))
            top_order = np.argsort(-utilities)[:top_pool_k]
            sub_emb = cand_embeddings[top_order]
            sub_util = np.maximum(utilities[top_order], 1e-4)

            chosen_sub = k_center_greedy_select(
                candidate_embeddings=sub_emb,
                labeled_embeddings=labeled_embeddings,
                budget=n,
                utility_weights=sub_util,
            )
            final_cand_idx = [int(top_order[i]) for i in chosen_sub]
        else:
            final_cand_idx = np.argsort(-utilities)[:n].tolist()

        selected_ids = [cand_records[i].sample_id for i in final_cand_idx]
        for sid in selected_ids:
            detailed_logs[sid]["selected"] = True

        return selected_ids, taxonomy, detailed_logs
