# CognitivePulse

**Biomarker Intelligence & Coaching Assistant — Preventive Brain Health Platform**

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-blue)](https://huggingface.co/spaces/kshamaasuresh/CognitivePulse)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7.6-orange)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red)](https://streamlit.io/)

> **Disclaimer:** This is a research and engineering demonstration prototype, not a validated clinical or diagnostic tool. It is not intended for medical use. Any real deployment in a health context would require clinical validation, regulatory review, IRB-approved studies, and licensed clinical oversight.

---

## What this project is

CognitivePulse is a five-stage applied ML and RAG system built to demonstrate AI engineering and domain literacy in the preventive brain health space. It mirrors the core product pipeline of companies like [BetterBrain](https://www.linkedin.com/company/betterbrainhealth/) — biomarker intake → risk stratification → personalised intervention ranking → grounded coaching → patient Q&A — using a real, peer-reviewed Alzheimer's research dataset and a stack of modern AI tooling.

The project was built to show, concretely, how machine learning and retrieval-augmented generation can add value to a preventive health product:

- **Risk stratification:** how do you turn a panel of biomarkers into an individual risk score that's explainable, not a black box?
- **Intervention prioritisation:** given a risk profile, how do you rank what to address first, weighted by both clinical impact and practical modifiability?
- **Grounded coaching:** how do you generate personalised health guidance that is anchored in real published research, with an automated check that it hasn't hallucinated?
- **Patient Q&A:** how do you build a conversational assistant that answers questions about a patient's *specific* results rather than giving generic health information?

---

## Live demo

**[→ Open CognitivePulse on HuggingFace Spaces](https://huggingface.co/spaces/kshamaasuresh/CognitivePulse)**

The app runs entirely on HuggingFace's free CPU tier. The first load takes ~2 minutes to install dependencies and train the risk model. Once loaded, all five stages are interactive.

---

## The five stages

### 📊 Stage 1 — Population Dashboard
Explores the underlying dataset before looking at any individual patient. Shows global XGBoost feature importance (by gain), diagnosis-stratified distributions for any continuous feature, and a correlation matrix across all modifiable risk factors. This gives context for interpreting individual patient scores.

### 👤 Stage 2 — Patient Risk Assessment
A structured biomarker intake form covering six sections — Demographics, Lifestyle, Medical History, Clinical Measurements, Cognitive & Functional, and Symptoms — with human-readable labels throughout (Male/Female/Prefer to self-identify, education levels by name, ethnicity labels, plain Yes/No for clinical history).

On submission, the XGBoost model produces:
- A risk score from 0–100 with a risk band (Low / Moderate / Elevated / High)
- A risk gauge chart
- A SHAP waterfall chart showing exactly which biomarkers drove the score up or down for that specific patient

### 🎯 Stage 3 — Intervention Priority Engine
Takes the SHAP values from Stage 2 and ranks the patient's modifiable risk factors by:

```
priority_score = |SHAP contribution| × domain actionability weight
```

Only features currently at adverse levels are included — the engine won't flag "improve your diet" if diet quality is already high. Outputs a ranked list with priority scores, SHAP magnitudes, and the patient's actual values, plus a horizontal bar chart for quick visual comparison.

### 🤖 Stage 4 — AI Coaching Brief
Retrieves relevant prevention literature for each prioritised intervention domain from a curated 14-paper corpus (covering cardiovascular risk, sleep, exercise, diet, diabetes, mental health, APOE4 genetics, and more), then generates a structured coaching brief via Groq's inference API (`openai/gpt-oss-120b`).

The brief is grounded strictly in the retrieved sources — the model is instructed not to add outside knowledge. A **RAGAS-style faithfulness check** then evaluates every factual claim in the generated text against the retrieved excerpts, classifying each as SUPPORTED, PARTIAL, or UNSUPPORTED and computing an overall faithfulness score. This is the most important evaluation step given the health-adjacent subject matter.

### 💬 Stage 5 — Patient Q&A Chatbot
A multi-turn conversational assistant that activates after the risk assessment. The system prompt is dynamically built from the patient's actual profile:

```
Risk score: 85.1/100 (HIGH risk band)
Key biomarkers: Systolic BP: 148, LDL Cholesterol: 158, Sleep Quality: 6.0 ...
Top risk drivers: SystolicBP (SHAP=+0.845), DietQuality (SHAP=+0.626) ...
Prioritised interventions: 1. Managing cardiovascular risk factors ...
```

This means the assistant answers about the patient's *specific* numbers, not generic health advice. Suggested starter questions are shown on first load. The model is instructed to use plain language, avoid diagnostic framing, and refer medical decisions to a qualified clinician.

---

## Technical stack

| Component | Technology |
|---|---|
| Risk model | XGBoost 1.7.6 with 5-fold stratified CV |
| Explainability | SHAP TreeExplainer (waterfall + summary plots) |
| Embeddings | `intfloat/e5-large-v2` via `sentence-transformers` |
| Vector store | FAISS (TF-IDF fallback for offline environments) |
| LLM inference | `openai/gpt-oss-120b` via Groq API |
| Faithfulness eval | RAGAS-style claim-level verification |
| Frontend | Streamlit + Plotly |
| Hosting | HuggingFace Spaces (CPU basic, free tier) |

---

## Repository structure

```
.
├── app.py                    # Streamlit application — all five stages
├── data_loader.py            # Dataset loading, preprocessing, synthetic fallback
├── risk_model.py             # XGBoost training, SHAP explainability, inference
├── intervention_engine.py    # Modifiability-weighted intervention priority ranking
├── rag_engine.py             # Literature retrieval, coaching generation, faithfulness check
├── data/
│   └── corpus.json           # Curated 14-entry literature corpus
├── requirements.txt
├── README.md                 # HuggingFace Space README (includes Space config header)
├── GITHUB_README.md          # This file
└── CognitivePulse_Colab.ipynb  # Step-by-step development and testing notebook
```

---

## Dataset

**El Kharoua, R. (2024). Alzheimer's Disease Dataset.**
DOI: [10.34740/KAGGLE/DSV/8668279](https://doi.org/10.34740/KAGGLE/DSV/8668279)
License: CC BY 4.0

2,149 patients, 33 features spanning demographics, lifestyle, clinical measurements, cognitive assessments, and symptom indicators. The dataset covers the same feature categories as a BetterBrain-style preventive assessment — cholesterol panel, blood pressure, BMI, sleep quality, physical activity, diet quality, APOE family history, MMSE score, diabetes, hypertension, and depression.

A synthetic fallback (statistically matched to published feature distributions) loads automatically if Kaggle credentials are not configured, so the demo always runs.

---

## Literature corpus

The 14-entry corpus in `data/corpus.json` covers the major modifiable risk factor domains identified in the 2024 Lancet Commission on dementia prevention:

| Domain | Key references |
|---|---|
| Cardiovascular risk | SPRINT MIND (JAMA, 2019); Lancet Commission 2024 |
| LDL cholesterol | Journal of Neurology systematic review, 2025 |
| Sleep & glymphatic clearance | Xie et al., Science, 2013; Nature Reviews Neuroscience, 2025 |
| Exercise & neuroplasticity | BDNF + NfL review, MDPI, 2025 |
| Diet (MIND/Mediterranean) | Morris et al., 2015; NEJM RCT, 2023 |
| Homocysteine & B vitamins | Clarke et al., NEJM, 2010 |
| Diabetes & insulin resistance | Type 3 diabetes hypothesis review, 2025 |
| Depression & social isolation | Lancet Public Health meta-analysis, 2025 |
| Smoking | Lancet Commission 2024 |
| Alcohol | Rehm & Shield, Neuropsychology Review, 2019 |
| Multidomain lifestyle (FINGER) | Kivipelto et al., Lancet, 2015; WW-FINGERS 2025 |
| APOE4 & lifestyle interaction | PMC12726239 meta-analysis, 2025 |
| Blood biomarkers (p-tau217) | Hansson et al., JAMA, 2023 |

---

## Development notebook

`CognitivePulse_Colab.ipynb` is a step-by-step notebook designed to run on Google Colab with a **GPU (T4)** runtime. It walks through:

1. Installing dependencies
2. Configuring API keys (Groq, Kaggle) via Colab Secrets
3. Writing all project files
4. EDA — class balance, correlation heatmap, feature distributions
5. XGBoost model training + CV evaluation
6. SHAP waterfall and summary plots for a sample patient
7. **PyTorch MLP on CUDA** — explicit GPU training as an alternative to XGBoost
8. Intervention priority ranking
9. RAG retrieval (sentence-transformers uses GPU automatically)
10. Coaching generation via Groq
11. RAGAS-style faithfulness evaluation
12. Deployment to HuggingFace Spaces

---

## Running locally

```bash
git clone https://github.com/kshamaasuresh/CognitivePulse
cd CognitivePulse
pip install -r requirements.txt

export GROQ_API_KEY=your_key        # from console.groq.com
export KAGGLE_USERNAME=your_username  # optional — uses synthetic data without this
export KAGGLE_KEY=your_kaggle_key

streamlit run app.py
```

---

## Known limitations

- The dataset does not include the most sensitive early Alzheimer's blood biomarkers (p-tau217, Aβ42/40, NfL, GFAP) — these are the core differentiators of clinical-grade preventive platforms. The model uses the 33 available lifestyle and clinical features.
- Gender is binary in the underlying dataset (Male=0, Female=1). "Prefer to self-identify" maps to Male for model computation — a known limitation noted in the UI.
- The XGBoost model is not calibrated; the risk score is a relative ranking tool, not a calibrated probability estimate.
- The LLM backend (openai/gpt-oss-120b via Groq) is a general-purpose open-weight model, not fine-tuned on clinical text.

## Future work

- Real blood biomarker panels (p-tau217, NfL, GFAP, Aβ42/40) when data access is available
- Longitudinal tracking: 3- and 6-month re-assessment trajectories with trend visualisation
- Model calibration (Platt scaling or isotonic regression)
- Fine-tuned coaching and Q&A models on clinical coaching transcripts
- Inclusive gender encoding as better-represented datasets become available
