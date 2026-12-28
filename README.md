# RETAIN: Reverse-Time Attention for Sequential EHR Prediction

PyTorch implementation of the RETAIN architecture (Choi et al., 2016) for sequential clinical event prediction over longitudinal patient visit histories.

**[View Notebook](retain-ehr-prediction.ipynb)**

---

## What this demonstrates

RETAIN predicts clinical outcomes (here: heart failure) from sequences of ICD diagnosis codes across multiple patient visits. The architecture is built for **interpretability** — a critical requirement for production healthcare ML — because it calculates attention weights for each visit and for the features within each visit. These weights make it possible to trace what a prediction relied on. This notebook uses them inside the model and does not extract or plot them.

### Architecture

**Input:** patient visit histories as sequences of ICD-9 diagnosis code sets (variable length, variable number of codes per visit), synthesized from MIMIC-III.

**Five-step forward pass:**
1. **Embedding** — map diagnosis codes to dense vectors; sum embeddings within each visit
2. **RNN-α (GRU)** — run in reverse time over visit sequence; output drives visit-level attention
3. **RNN-β (GRU)** — run in reverse time over visit sequence; output drives attention on the features within each visit
4. **Dual attention sum** — α (scalar per visit) weights visit importance; β (vector per visit) weights feature importance within visits; context vector = Σ αᵢ · βᵢ · embeddingᵢ
5. **Linear + Sigmoid** — binary prediction (heart failure: yes/no)

### Key implementation details
- Reverse-time processing: both GRUs process visits in reverse chronological order, capturing recency effects
- Sequence masking: variable-length visit histories handled via padding masks applied at both the code level (within visits) and visit level (across the timeline)
- Two levels of attention: one weight per visit, and one weight per embedding dimension within each visit
- Evaluation: precision, recall, F1, and ROC-AUC reported per epoch; hyperparameter sensitivity analysis across learning rate × embedding dimension grid

---

## Relevance to healthcare payer ML

These are possible uses, not something tested in this notebook.

| Payer use case | How RETAIN could apply |
|---|---|
| **Member risk scoring** | Predict high-cost members from longitudinal claims/encounter sequences |
| **Readmission prediction** | Predict 30/90-day readmission from visit sequence of ICD codes |
| **Prior auth triage** | Identify members whose diagnosis history predicts high-cost procedures |
| **HEDIS/STARS measure prediction** | Predict which members will miss quality measures based on care gap history |
| **Claims-based predictive modeling** | General framework for any binary outcome predicted from sequential ICD/CPT codes |

Because its attention weights can be inspected, RETAIN is a useful starting point where a prediction has to be explained.

---

## Skills demonstrated
`PyTorch` · `GRU` · `Attention Mechanisms` · `EHR Sequence Modeling` · `ICD Coding` · `Sequence Masking` · `Binary Classification` · `BCELoss` · `Model Validation` · `Precision / Recall / F1 / ROC-AUC` · `Hyperparameter Tuning` · `MIMIC-III`

## Dataset
Synthesized from [MIMIC-III](https://mimic.physionet.org/) — 1,000 patients, 619 unique ICD-9 codes, binary heart failure label.
