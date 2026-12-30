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
