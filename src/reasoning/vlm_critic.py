import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.core.cache import VLMResponseCache
from src.core.schema import FailureMode, SampleRecord, VLMReasoningResult
from src.reasoning.visual_prompter import (
    compute_intrinsic_image_signals,
    create_visual_prompt_image,
)


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Robustly parse JSON object even when wrapped in markdown code fences or CoT preamble."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class VLMCriticEngine:
    """
    Implements Module 1 (Validation Error & Failure-Mode Profiler) and
    Module 2 (Two-Stage Coarse-to-Fine Candidate Funnel + Structured VLM CoT Reasoning).
    Supports backends:
      - 'qwen_local': Open-source Qwen/Qwen2.5-VL-3B-Instruct on Colab/Kaggle GPU (100% free & reproducible)
      - 'gemini': Google Gemini 2.5 Flash API via google-genai SDK
      - 'heuristic_mock': Deterministic image-signal analyzer for instant CPU unit testing
    """

    def __init__(
        self,
        backend: str = "qwen_local",
        cache_path: str = "./cache/vlm_bus_bra_cache.jsonl",
        qwen_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        gemini_model_id: str = "gemini-2.5-flash",
    ) -> None:
        self.backend = backend.lower().strip()
        self.cache = VLMResponseCache(cache_path)
        self.qwen_model_id = qwen_model_id
        self.gemini_model_id = gemini_model_id

        self._qwen_model = None
        self._qwen_processor = None
        self._gemini_client = None

    def _ensure_backend_loaded(self) -> None:
        if self.backend == "heuristic_mock":
            return
        if self.backend == "gemini":
            if self._gemini_client is None:
                from google import genai
                api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not api_key:
                    raise EnvironmentError("GEMINI_API_KEY environment variable is required for backend='gemini'.")
                self._gemini_client = genai.Client(api_key=api_key)
            return
        if self.backend == "qwen_local":
            if self._qwen_model is None:
                import torch
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

                print(f"[VLM] Loading open-source VLM: {self.qwen_model_id} ...")
                dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                self._qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.qwen_model_id,
                    torch_dtype=dtype,
                    device_map="auto",
                )
                self._qwen_processor = AutoProcessor.from_pretrained(
                    self.qwen_model_id,
                    min_pixels=224 * 28 * 28,
                    max_pixels=448 * 28 * 28,
                )
                self._qwen_model.eval()
            return
        raise ValueError(f"Unsupported VLM backend: {self.backend}")

    def _generate_vlm_json(self, prompt: str, image_paths: List[Path]) -> Dict[str, Any]:
        self._ensure_backend_loaded()

        if self.backend == "gemini":
            pil_images = [Image.open(p).convert("RGB") for p in image_paths]
            contents = [*pil_images, prompt]
            resp = self._gemini_client.models.generate_content(
                model=self.gemini_model_id,
                contents=contents,
            )
            return _extract_json_object(resp.text)

        if self.backend == "qwen_local":
            import torch
            from qwen_vl_utils import process_vision_info

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            pil_imgs = [Image.open(p).convert("RGB") for p in image_paths]
            content_items = [{"type": "image", "image": img} for img in pil_imgs]
            content_items.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content_items}]

            text = self._qwen_processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self._qwen_processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self._qwen_model.device)

            with torch.no_grad():
                generated_ids = self._qwen_model.generate(**inputs, max_new_tokens=384, do_sample=False)
            trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self._qwen_processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            return _extract_json_object(output_text)

        raise RuntimeError("Invalid backend dispatch.")

    # -------------------------------------------------------------------------
    # MODULE 1: Validation Error & Failure-Mode Profiler
    # -------------------------------------------------------------------------
    def discover_failure_taxonomy(
        self,
        val_records: List[SampleRecord],
        round_idx: int,
        max_errors: int = 16,
    ) -> List[FailureMode]:
        """Inspect worst Validation errors (FP & FN) and synthesize semantic Failure Mode Taxonomy F_t."""
        errors = [r for r in val_records if r.pred_label != r.label]
        errors.sort(key=lambda r: r.loss_value, reverse=True)
        top_errors = errors[:max_errors]

        if not top_errors:
            return [
                FailureMode(
                    mode_id="FM-1",
                    name="Ambiguous BI-RADS 3/4 Lesion Boundary",
                    description="Subtle irregular or microlobulated margins difficult to separate from benign fibroadenoma.",
                    visual_cues="Hypoechoic mass with indistinct border or mild posterior acoustic shadowing.",
                    severity_weight=0.8,
                )
            ]

        fn_count = sum(1 for r in top_errors if r.label == 1 and r.pred_label == 0)
        fp_count = sum(1 for r in top_errors if r.label == 0 and r.pred_label == 1)
        cache_key = f"taxonomy_r{round_idx}_err{len(errors)}_" + "_".join(
            r.sample_id for r in top_errors[:6]
        )
        cached = self.cache.get(cache_key)
        if cached and "failure_modes" in cached:
            return [FailureMode.from_dict(m) for m in cached["failure_modes"]]

        if self.backend == "heuristic_mock":
            modes = self._default_medical_taxonomy(fn_count=fn_count, fp_count=fp_count)
            self.cache.set(cache_key, {"failure_modes": [m.to_dict() for m in modes]})
            return modes

        # Build visual cards for top 4 representative errors (2 FN + 2 FP when available)
        fns = [r for r in top_errors if r.label == 1][:2]
        fps = [r for r in top_errors if r.label == 0][:2]
        rep_errors = (fns + fps)[:4] or top_errors[:4]
        cards = [
            create_visual_prompt_image(r, include_ground_truth=True) for r in rep_errors
        ]

        err_summary_lines = [
            f"- {r.sample_id}: GT={r.label_name} (BI-RADS {r.metadata.get('birads')}, "
            f"Device={r.metadata.get('device')}), PredProbMalignant={r.pred_prob:.2f}, Loss={r.loss_value:.2f}"
            for r in top_errors
        ]
        prompt = (
            "You are an expert breast ultrasound AI error analyst.\n"
            f"On the validation set (Round {round_idx}), our CNN classifier made {len(errors)} errors "
            f"(Top-{len(top_errors)} worst errors include {fn_count} False Negatives and {fp_count} False Positives).\n"
            "Summary of worst validation errors:\n"
            + "\n".join(err_summary_lines)
            + "\n\nInspect the attached error cards (green box = lesion region) and synthesize 4 distinct "
            "semantic Failure Modes explaining WHY the vision model fails. Return STRICT JSON only:\n"
            "{\n"
            '  "failure_modes": [\n'
            '    {"mode_id": "FM-1", "name": "...", "description": "...", "visual_cues": "...", "severity_weight": 0.85}\n'
            "  ]\n"
            "}"
        )

        try:
            data = self._generate_vlm_json(prompt, cards)
            raw_modes = data.get("failure_modes", [])
            modes = [FailureMode.from_dict(m) for m in raw_modes[:6]]
            if not modes:
                modes = self._default_medical_taxonomy(fn_count, fp_count)
        except Exception as exc:
            print(f"[VLM Warning] Taxonomy generation fallback triggered ({exc})")
            modes = self._default_medical_taxonomy(fn_count, fp_count)

        self.cache.set(cache_key, {"failure_modes": [m.to_dict() for m in modes]})
        return modes

    @staticmethod
    def _default_medical_taxonomy(fn_count: int, fp_count: int) -> List[FailureMode]:
        fn_w = 0.90 if fn_count >= fp_count else 0.75
        fp_w = 0.85 if fp_count > fn_count else 0.70
        return [
            FailureMode(
                mode_id="FM-1",
                name="Posterior Acoustic Shadowing Masking Malignant Margin",
                description="Strong dark acoustic shadow obscures irregular lower lesion boundary, causing False Negatives.",
                visual_cues="Dark vertical shadow beneath hypoechoic mass with indistinct lower border.",
                severity_weight=fn_w,
            ),
            FailureMode(
                mode_id="FM-2",
                name="Non-parallel / Irregular Spiculated BI-RADS 4/5 Mass",
                description="Taller-than-wide or angular/spiculated mass missed by overconfident benign prior.",
                visual_cues="Irregular shape, non-parallel orientation, angular margins, heterogeneous echo.",
                severity_weight=0.88,
            ),
            FailureMode(
                mode_id="FM-3",
                name="Lobulated Benign Fibroadenoma Mimicking Malignancy",
                description="Large lobulated or heterogeneous benign lesion triggers False Positive alarm.",
                visual_cues="Oval/lobulated mass with circumscribed border but internal echo heterogeneity.",
                severity_weight=fp_w,
            ),
            FailureMode(
                mode_id="FM-4",
                name="Cross-Device Speckle Contrast Shift",
                description="High speckle noise or gain variation across ultrasound scanners degrades confidence calibration.",
                visual_cues="Coarse granular speckle texture with low lesion-to-tissue contrast.",
                severity_weight=0.65,
            ),
        ]

    # -------------------------------------------------------------------------
    # MODULE 2: Two-Stage Candidate Funnel & Structured VLM CoT Scorer
    # -------------------------------------------------------------------------
    def shortlist_candidates(
        self,
        unlabeled_records: List[SampleRecord],
        unlabeled_embeddings: np.ndarray,
        val_records: List[SampleRecord],
        val_embeddings: np.ndarray,
        shortlist_size: int,
    ) -> List[int]:
        """
        Stage 2a Coarse Filter: Combines CV predictive uncertainty with cosine similarity
        to Validation Error embeddings so even OVERCONFIDENT BLIND-SPOT candidates are rescued!
        """
        if len(unlabeled_records) <= shortlist_size:
            return list(range(len(unlabeled_records)))

        unc = np.array([r.cv_uncertainty for r in unlabeled_records], dtype=np.float32)
        err_mask = np.array([r.pred_label != r.label for r in val_records], dtype=bool)

        if err_mask.any() and len(val_embeddings) == len(val_records):
            err_emb = val_embeddings[err_mask]
            # Cosine similarity since embeddings are L2-normalized
            sim_matrix = unlabeled_embeddings @ err_emb.T
            max_err_sim = np.clip(sim_matrix.max(axis=1), 0.0, 1.0)
        else:
            max_err_sim = np.zeros_like(unc)

        coarse_score = 0.55 * unc + 0.45 * max_err_sim
        top_indices = np.argsort(-coarse_score)[:shortlist_size]
        return top_indices.tolist()

    def reason_on_candidates(
        self,
        candidates: List[SampleRecord],
        taxonomy: List[FailureMode],
        round_idx: int,
    ) -> Dict[str, VLMReasoningResult]:
        """Stage 2b Fine Reasoning: Evaluate shortlisted candidates with VLM Structured CoT + JSONL Cache."""
        tax_text = "\n".join(
            f"- {m.mode_id} ({m.name}, weight={m.severity_weight:.2f}): {m.visual_cues}"
            for m in taxonomy
        )
        mode_weights = {m.mode_id: m.severity_weight for m in taxonomy}

        results: Dict[str, VLMReasoningResult] = {}
        for rec in candidates:
            cache_key = f"{self.backend}::cand::{rec.sample_id}::r{round_idx}"
            cached = self.cache.get(cache_key)
            if cached is not None:
                results[rec.sample_id] = VLMReasoningResult.from_dict(rec.sample_id, cached)
                continue

            if self.backend == "heuristic_mock":
                res = self._heuristic_mock_reason(rec, taxonomy)
                self.cache.set(cache_key, res.to_dict())
                results[rec.sample_id] = res
                continue

            card_path = create_visual_prompt_image(rec, include_ground_truth=False)
            signals = compute_intrinsic_image_signals(rec.image_path)
            prompt = (
                "You are a Senior Breast Ultrasound Radiologist & Active Learning Data Curator.\n"
                "Evaluate whether this unlabeled ultrasound scan should be prioritized for expert annotation.\n\n"
                f"Current CNN Model Weaknesses (Failure Taxonomy):\n{tax_text}\n\n"
                f"Current CNN Prediction on this image: P(Malignant)={rec.pred_prob:.2f}, "
                f"Normalized Entropy={rec.cv_uncertainty:.2f}.\n"
                f"Objective signal stats: contrast={signals['contrast']}, "
                f"dark_shadow_ratio={signals['dark_shadow_ratio']}, edge_energy={signals['edge_energy']}.\n\n"
                "Reason step-by-step:\n"
                "1. Observe lesion morphology (margins, orientation, echogenicity, acoustic shadowing) vs severe artifacts/blur.\n"
                "2. Decide if uncertainty is EPISTEMIC (clear diagnostic features matching a hard/rare failure mode -> HIGH value) "
                "or ALEATORIC (corrupted, extreme shadow/noise with no discernible mass structure -> LOW quality).\n"
                "3. Match against the Failure Taxonomy.\n\n"
                "Respond with STRICT JSON ONLY:\n"
                "{\n"
                '  "visual_observations": "concise morphological description",\n'
                '  "uncertainty_nature": "epistemic or aleatoric",\n'
                '  "matched_failure_mode": "FM-1 or FM-2 or NONE",\n'
                '  "epistemic_value": 0.0_to_1.0,\n'
                '  "image_quality": 0.0_to_1.0,\n'
                '  "failure_match_score": 0.0_to_1.0,\n'
                '  "rationale": "1-2 sentence explanation why this sample should be selected or rejected"\n'
                "}"
            )

            try:
                raw_json = self._generate_vlm_json(prompt, [card_path])
                res = VLMReasoningResult.from_dict(rec.sample_id, raw_json)
                # Blend explicit taxonomy weight if a valid FM-k was matched
                if res.matched_failure_mode in mode_weights:
                    res.failure_match_score = float(
                        0.5 * res.failure_match_score + 0.5 * mode_weights[res.matched_failure_mode]
                    )
            except Exception as exc:
                print(f"[VLM Warning] Fallback on {rec.sample_id}: {exc}")
                res = self._heuristic_mock_reason(rec, taxonomy)

            self.cache.set(cache_key, res.to_dict())
            results[rec.sample_id] = res

        return results

    @staticmethod
    def _heuristic_mock_reason(
        rec: SampleRecord, taxonomy: List[FailureMode]
    ) -> VLMReasoningResult:
        """Deterministic image-signal analyzer used ONLY for offline CPU smoke tests."""
        sig = compute_intrinsic_image_signals(rec.image_path)
        # Penalize extreme low-contrast or clipped/corrupted frames (aleatoric proxy)
        is_corrupted = sig["contrast"] < 0.08 or sig["dark_shadow_ratio"] > 0.65
        quality = 0.25 if is_corrupted else min(1.0, 0.55 + 1.8 * sig["contrast"])
        nature = "aleatoric" if is_corrupted else "epistemic"
        epistemic = 0.20 if is_corrupted else min(1.0, 0.45 + 0.45 * rec.cv_uncertainty + 0.8 * sig["edge_energy"])
        fm_id = taxonomy[0].mode_id if (taxonomy and not is_corrupted) else "NONE"
        fm_score = taxonomy[0].severity_weight if fm_id != "NONE" else 0.1
        return VLMReasoningResult(
            sample_id=rec.sample_id,
            visual_observations=f"Contrast={sig['contrast']:.2f}, EdgeEnergy={sig['edge_energy']:.3f}",
            uncertainty_nature=nature,
            matched_failure_mode=fm_id,
            epistemic_value=epistemic,
            image_quality=quality,
            failure_match_score=fm_score,
            rationale=(
                "Rejected due to severe low-contrast/shadow artifact (aleatoric noise)."
                if is_corrupted
                else f"Clear lesion boundary cues matching {fm_id} with high epistemic value."
            ),
        )
