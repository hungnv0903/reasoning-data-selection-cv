# Week 1 Experimental Results — BUS-BRA Breast Ultrasound Active Learning

## 1. Patient-Level Dataset Split (Zero Patient Leakage Verified)
- **Train Pool:** `1320` images (Initial Seed $D_0$: `150`, Unlabeled Pool: `1170`)
- **Validation Set:** `283` images
- **Test Set:** `272` images

## 2. Quantitative Active Learning Benchmark (Held-out Test Set)

| Method | Round | Labeled Images | Test AUC-ROC | Test Macro-F1 | Balanced Acc | Malignant Sensitivity | Specificity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random` | 0 | 150 | **0.7785** | 0.6843 | 0.6964 | 0.6591 | 0.7337 |
| `random` | 1 | 200 | **0.7643** | 0.6883 | 0.7053 | 0.6932 | 0.7174 |
| `random` | 2 | 250 | **0.7985** | 0.7169 | 0.7268 | 0.6818 | 0.7717 |
| `random` | 3 | 300 | **0.8381** | 0.7509 | 0.7540 | 0.6818 | 0.8261 |
| `reasoning` | 0 | 150 | **0.7785** | 0.6843 | 0.6964 | 0.6591 | 0.7337 |
| `reasoning` | 1 | 200 | **0.7825** | 0.7294 | 0.7218 | 0.5795 | 0.8641 |
| `reasoning` | 2 | 250 | **0.7452** | 0.6598 | 0.6504 | 0.4205 | 0.8804 |
| `reasoning` | 3 | 300 | **0.7698** | 0.6692 | 0.6697 | 0.5568 | 0.7826 |
| `uncertainty` | 0 | 150 | **0.7785** | 0.6843 | 0.6964 | 0.6591 | 0.7337 |
| `uncertainty` | 1 | 200 | **0.7800** | 0.7092 | 0.7152 | 0.6477 | 0.7826 |
| `uncertainty` | 2 | 250 | **0.7509** | 0.6672 | 0.6667 | 0.5455 | 0.7880 |
| `uncertainty` | 3 | 300 | **0.7627** | 0.6879 | 0.6927 | 0.6136 | 0.7717 |

## 3. Area Under Learning Curve (AULC Summary)

- **`random`**: Mean-Normalized AULC (AUC-ROC) = `0.7904` | AULC (Macro-F1) = `0.7076`
- **`uncertainty`**: Mean-Normalized AULC (AUC-ROC) = `0.7672` | AULC (Macro-F1) = `0.6875`
- **`reasoning`**: Mean-Normalized AULC (AUC-ROC) = `0.7673` | AULC (Macro-F1) = `0.6887`

## 4. Discovered Failure Mode Taxonomy (Round 1 Validation Error Profiling)

- **FM-1 — False Positive due to Low Contrast** *(Severity: 0.85)*: The lesion appears similar to surrounding tissue, leading to a low probability of malignancy.
- **FM-2 — False Negative due to High Contrast** *(Severity: 0.85)*: The lesion is highly reflective or has high contrast with surrounding tissue, leading to a high probability of malignancy.
- **FM-3 — Misclassification due to Similarity in Texture** *(Severity: 0.85)*: Lesions with similar texture patterns are misclassified as benign.
- **FM-4 — Overfitting to Specific Device** *(Severity: 0.85)*: The model is overconfident on specific devices, leading to incorrect predictions.

## 5. Qualitative VLM Chain-of-Thought Examples (Round 1)

- **[SELECTED] `bus_0737-s`** (BI-RADS `3`, True=`benign`, CV Entropy=`0.96`, VLM Quality=`0.80`, Epistemic=`0.96`, Final $U_{AL}$=`0.735`): *The lesion has low contrast with the surrounding tissue, which is indicative of FM-1. The normalized entropy value of 0.96 suggests high confidence in the prediction, but the low contrast may lead to misinterpretation by the model.*
- **[SELECTED] `bus_0145-l`** (BI-RADS `3`, True=`benign`, CV Entropy=`1.00`, VLM Quality=`0.75`, Epistemic=`0.95`, Final $U_{AL}$=`0.699`): *The lesion has low contrast with the surrounding tissue, which is characteristic of FM-1. The presence of severe artifacts and blurring suggests that the image quality is poor, further supporting the need for expert annotation.*
- **[SELECTED] `bus_0510-r`** (BI-RADS `2`, True=`benign`, CV Entropy=`0.98`, VLM Quality=`0.70`, Epistemic=`0.98`, Final $U_{AL}$=`0.659`): *The lesion has low contrast with the surrounding tissue, which is a common issue leading to false positives in low-contrast areas. The high entropy value also suggests that the uncertainty is epistemic, indicating that there are clear diagnostic features that match a hard/rare failure mode.*
- **[FILTERED ALEATORIC NOISE] `bus_0766-s`** (High CV Entropy=`0.99`, VLM Quality=`0.00`, Final $U_{AL}$=`0.000`): *The presence of severe artifacts and blurring suggests that the image quality is extremely poor, which aligns with the aleatoric nature of the uncertainty. The lesion's morphology does not match any known failure modes, indicating that it is likely a false positive due to low contrast.*
- **[FILTERED ALEATORIC NOISE] `bus_0255-l`** (High CV Entropy=`0.98`, VLM Quality=`0.00`, Final $U_{AL}$=`0.000`): *The presence of severe artifacts and blurring makes it challenging to identify the lesion clearly, which aligns with the FM-1 failure mode where low contrast between the lesion and surrounding tissue results in indistinct borders.*
