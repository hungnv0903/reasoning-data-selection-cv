# ReDS-CV: Reasoning-driven Data Selection for Computer Vision

An end-to-end **Vision-Language Model (VLM) Data Engine** that performs automated **Error Analysis**, **Structured Chain-of-Thought Visual Reasoning**, and **Active Data Selection / Label Auditing** to train downstream Computer Vision models with minimal human annotation budget.

Developed at **VinUniversity (CECS)** under the supervision of **Dr. Nguyen Ha Thanh**, targeting high-impact Data-Centric AI workflows in:
- **Medical Imaging CAD (Vinmec track):** Breast Ultrasound Lesion Diagnosis on [**BUS-BRA**](https://github.com/wgomezf/BUS-BRA) (1,875 scans, 1,064 patients, BI-RADS 2–5).
- **Autonomous Driving Perception (VinFast track):** Multi-class 2D Traffic Object Detection on [**BDD100K**](https://github.com/bdd100k/bdd100k).

---

## Architecture Overview (`ReDS-CV`)

Traditional **Uncertainty-based Active Learning** frequently falls into the *Uncertainty Trap*: selecting corrupted/unlearnable artifacts (*aleatoric noise*), missing overconfident blind spots, and picking redundant batches without human-interpretable explanations.

**ReDS-CV** overcomes these limitations via a closed-loop 3-module architecture:
1. **Module 1 — VLM Validation Error & Failure-Mode Profiler:** Diagnoses False Positives and False Negatives on the validation set to synthesize an explicit semantic **Failure Mode Taxonomy** $\mathcal{F}_t$.
2. **Module 2 — Two-Stage Coarse-to-Fine Candidate Funnel & Structured VLM CoT Critic:**
   - *Stage 2a (Blind-Spot-Aware Screening):* Combines CV predictive entropy with cosine similarity to validation-error embeddings to shortlist top $M = 3B$ candidates (rescuing overconfident blind spots while cutting VLM compute by ~80%).
   - *Stage 2b (Visual Prompting + Structured JSON Reasoning):* Evaluates candidate visual cards via `Qwen2.5-VL-3B/7B-Instruct` (open-source GPU) or `Gemini 2.5 Flash` (API), backed by a persistent `JSONL` response cache.
3. **Module 3 — Quality-Gated Epistemic & Diversity-Aware Acquisition:**
   $$U_{\text{AL}}(x_i) = q_i \cdot \left( \alpha \cdot \hat{u}_{\text{CV}}(x_i) + \beta \cdot v_i + \gamma \cdot w_{\text{match}}(x_i, \mathcal{F}_t) \right)$$
   followed by utility-weighted **K-Center Greedy** selection in L2-normalized feature space.

---

## Quick Start (Week 1 — `BUS-BRA` End-to-End POC)

### Option A: 1-Click Cloud GPU Execution (Google Colab / Kaggle Free T4)
Open [`notebooks/week1_bus_bra_poc.ipynb`](notebooks/week1_bus_bra_poc.ipynb) in Google Colab or Kaggle (enable **T4 GPU**) and click **Run All**. It automatically downloads `BUS-BRA` from Zenodo, verifies zero patient-level leakage, runs all 3 baselines (`Random`, `Uncertainty`, `Reasoning`), and exports metrics & plots.

### Option B: Command-Line Execution
```bash
pip install -r requirements.txt

# 1. With Open-Source Qwen2.5-VL-3B-Instruct on GPU (100% free & reproducible):
pip install transformers accelerate qwen-vl-utils
python -m src.pipelines.run_week1_bus_bra --config configs/bus_bra_week1.yaml --vlm-backend qwen_local

# 2. Or with Google Gemini 2.5 Flash API:
pip install google-genai
export GEMINI_API_KEY="your_api_key"
python -m src.pipelines.run_week1_bus_bra --config configs/bus_bra_week1.yaml --vlm-backend gemini

# 3. Run offline CPU smoke test:
python tests/smoke_test_local.py
```

---

## Week 1 Initial Experimental Results (`BUS-BRA` Active Learning POC)

- **Strict Patient-Level Split (Zero Patient Leakage Verified across 1,064 patients / 1,875 scans):**
  - `Train Pool`: **1,320** images (Initial Seed $D_0$: **150**, Unlabeled Pool: **1,170**)
  - `Validation Set`: **283** images | `Held-out Test Set`: **272** images
- **Base CV Classifier:** `DenseNet-121` (Two-phase head-warmup + differential LR fine-tuning, validation-calibrated threshold)
- **VLM Reasoning Critic:** Open-source `Qwen/Qwen2.5-VL-3B-Instruct` on T4 GPU (Coarse-to-Fine $M = 3B = 150$ funnel + persistent `JSONL` cache)

![Week 1 Learning Curves](results/week1/week1_learning_curves.png)

| Method | Round 0 (150) AUC / F1 | Round 1 (200) AUC / F1 | Round 2 (250) AUC / F1 | Round 3 (300) AUC / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Random Sampling** | 0.7785 / 0.6843 | 0.7643 / 0.6883 | **0.7985 / 0.7169** | **0.8381 / 0.7509** |
| **Uncertainty (Entropy)** | 0.7785 / 0.6843 | 0.7800 / 0.7092 | 0.7509 / 0.6672 | 0.7627 / 0.6879 |
| **VLM Reasoning (Ours)** | 0.7785 / 0.6843 | **0.7825 / 0.7294** | 0.7452 / 0.6598 | 0.7698 / 0.6692 |

**Key Week 1 Findings:**
1. **Strong Low-Budget / Cold-Start Gain (Round 1, 150 → 200 scans):** `VLM Reasoning` leads all methods on Test **AUC-ROC (`0.7825`)**, **Macro-F1 (`0.7294`, +4.11% over Random, +2.02% over Entropy)**, and **Accuracy (`77.21%`, +6.25% over Random)**.
2. **Aleatoric Noise Rejection:** VLM quality gating ($q_i$) successfully filtered out severely degraded high-entropy scans (e.g., `bus_0766-s` with Entropy `0.99`, assigned $q_i = 0.00$), achieving significantly higher mean visual quality on selected vs. rejected candidates (`0.654` vs. `0.491` in Round 1; `0.632` vs. `0.448` in Round 3).
3. **Zero-Shot Clinical Borderline Targeting & Distribution Shift Insight:** Without access to BI-RADS labels, `76%–82%` of VLM-selected samples fell into the clinically ambiguous **BI-RADS 3 & 4** categories (e.g., 41/50 samples in Round 3). Concentrating heavily on atypical borderline BI-RADS 3/4 cases induced Active Learning decision-boundary shift in Rounds 2–3 compared to i.i.d. Random sampling — motivating **Distribution-Anchored Hybrid Acquisition** and **Multi-Seed Evaluation** in Week 2.

---

## Repository Structure
```text
reasoning-data-selection-cv/
├── configs/
│   └── bus_bra_week1.yaml        # Hyperparameters & Active Learning protocol
├── src/
│   ├── core/                     # Unified SampleRecord schema & persistent JSONL VLM Cache
│   ├── data/                     # Auto-downloader & Zero-Leakage Patient-Level Splitter
│   ├── models/                   # ConvNeXt-Tiny / ResNet-50 wrapper with embedding extraction
│   ├── reasoning/                # Visual Prompter + Module 1 & 2 VLM Critic (Qwen2.5-VL / Gemini)
│   ├── selectors/                # Random, Entropy Uncertainty, and ReDS-CV Reasoning Selector
│   └── pipelines/                # End-to-end experiment runner, AULC & plot/markdown exporter
├── notebooks/
│   └── week1_bus_bra_poc.ipynb   # Ready-to-run Colab / Kaggle T4 GPU notebook
├── tests/
│   └── smoke_test_local.py       # Self-contained offline integration test
└── results/                      # Generated CSV metrics, learning curves & CoT reasoning logs
```
