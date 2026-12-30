from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


def _clamp01(val: float) -> float:
    try:
        return max(0.0, min(1.0, float(val)))
    except (TypeError, ValueError):
        return 0.5


@dataclass
class SampleRecord:
    """Unified sample schema shared across Medical (BUS-BRA) and Driving (BDD100K) tasks."""
    sample_id: str
    case_id: str
    image_path: str
    label: int                          # 0 = benign, 1 = malignant (for classification)
    label_name: str
    mask_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Populated dynamically after Base CV Model inference
    pred_prob: float = 0.5
    pred_label: int = 0
    cv_uncertainty: float = 0.0         # Normalized predictive entropy in [0, 1]
    loss_value: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FailureMode:
    """A single semantic blind spot discovered on the Validation Set by Module 1."""
    mode_id: str
    name: str
    description: str
    visual_cues: str
    severity_weight: float = 0.5

    def __post_init__(self) -> None:
        self.severity_weight = _clamp01(self.severity_weight)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FailureMode":
        return cls(
            mode_id=str(data.get("mode_id", "FM-1")),
            name=str(data.get("name", "General Ambiguity")),
            description=str(data.get("description", "")),
            visual_cues=str(data.get("visual_cues", "")),
            severity_weight=_clamp01(data.get("severity_weight", 0.5)),
        )


@dataclass
class VLMReasoningResult:
    """Structured Chain-of-Thought output produced by Module 2 (VLM Critic)."""
    sample_id: str
    visual_observations: str
    uncertainty_nature: str             # "epistemic" or "aleatoric"
    matched_failure_mode: str           # mode_id from FailureTaxonomy or "NONE"
    epistemic_value: float              # v_i in [0, 1]
    image_quality: float                # q_i in [0, 1]
    failure_match_score: float          # w_match in [0, 1]
    label_error_prob: float = 0.0       # s_i in [0, 1] (used in Track B Label Auditing)
    rationale: str = ""

    def __post_init__(self) -> None:
        nature = str(self.uncertainty_nature).strip().lower()
        self.uncertainty_nature = "aleatoric" if "aleatoric" in nature else "epistemic"
        self.epistemic_value = _clamp01(self.epistemic_value)
        self.image_quality = _clamp01(self.image_quality)
        self.failure_match_score = _clamp01(self.failure_match_score)
        self.label_error_prob = _clamp01(self.label_error_prob)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, sample_id: str, data: Dict[str, Any]) -> "VLMReasoningResult":
        return cls(
            sample_id=sample_id,
            visual_observations=str(data.get("visual_observations", "")),
            uncertainty_nature=str(data.get("uncertainty_nature", "epistemic")),
            matched_failure_mode=str(data.get("matched_failure_mode", "NONE")),
            epistemic_value=_clamp01(data.get("epistemic_value", 0.5)),
            image_quality=_clamp01(data.get("image_quality", 0.8)),
            failure_match_score=_clamp01(data.get("failure_match_score", 0.5)),
            label_error_prob=_clamp01(data.get("label_error_prob", 0.0)),
            rationale=str(data.get("rationale", data.get("reasoning_rationale", ""))),
        )
