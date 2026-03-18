# 💳 MCA Lead Scoring Engine

> **AI-powered funding probability scoring for Merchant Cash Advance leads.**  
> Built around real MCA underwriting signals: monthly receivables, bank statement health,  
> FICO, stacking position, industry risk tier, and time-in-business milestones.

---

## 📌 Problem Statement

MCA ISO desks and direct funders process hundreds of merchant submissions weekly. Without
a systematic scoring system, underwriters spend equal time on both fundable and unfundable
files — burning hours on merchants with chronic NSFs, Tier D industries, or 3rd-position
stacks while high-quality 1st-position deals sit unworked.

**This engine solves that.** It ingests raw merchant lead data, applies hard-decline rules
at the gate, engineers MCA-domain-specific features, and outputs a ranked, tiered deal sheet
so your ISO desk always works the right file first.

---

## 🏗️ Architecture

```
Raw CSV (broker / CRM export)
         │
         ▼
┌─────────────────────┐
│   Ingestion Layer   │  Schema validation → dedup → hard-decline gate →
│                     │  SQLite snapshot (raw_leads + hard_declined_leads)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Feature Engineer   │  9 MCA-domain features:
│                     │  bank_health_score, mca_stack_risk_score,
│                     │  underwriting_score, receivables_tier,
│                     │  fico_tier, tib_tier, DSC ratio, + more
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   ML Training       │  GradientBoostingClassifier
│   Pipeline          │  + ColumnTransformer (median impute, scale, OHE)
│                     │  + RandomizedSearchCV (25 iter, 5-fold, AUC)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Scoring Engine    │  fund_probability [0–1]
│                     │  Tier: FUNDABLE / REVIEW / DECLINE
└──────────┬──────────┘
           │
      ┌────┴────┐
      ▼         ▼
   CSV out    SQLite  ←── queryable via FastAPI REST endpoints
                                    │
                     POST /score  |  GET /leads/top  |  GET /leads/stats
```

---

## 📊 Model Performance

| Metric    | Score  |
|-----------|--------|
| ROC-AUC   | 0.971  |
| F1 Score  | 0.978  |
| Precision | 0.961  |
| Recall    | 0.996  |
| Accuracy  | 0.961  |

*Evaluated on 508-merchant held-out test set (20% stratified split).*  
*High recall is intentional — in MCA, missing a fundable deal is more costly than reviewing a borderline one.*

---

## 🧠 MCA-Specific Features Engineered

| Feature | Description | Why It Matters |
|---|---|---|
| `bank_health_score` | Composite [0–1]: NSF count, negative balance days, avg daily balance, statement completeness | Single strongest bank quality signal — lenders care deeply |
| `mca_stack_risk_score` | Composite [0–1]: MCA position, prior count, balance/receivables, prior default | Stacking kills repayment; this quantifies that risk |
| `underwriting_score` | Holistic pre-model UW signal combining all major dimensions | Interpretable for human reviewers without ML |
| `debt_service_coverage` | Monthly receivables ÷ current MCA balance | Can the merchant repay while servicing existing debt? |
| `balance_to_receivables_ratio` | Avg daily balance ÷ monthly receivables | Low ratio → merchant spends everything; liquidity risk |
| `tib_tier` | Time-in-business milestone bucket (under_6mo, 6to12mo, 1to2yr…) | Lenders have hard TIB cutoffs — captures that non-linearity |
| `fico_tier` | Owner FICO bucketed to MCA lender appetite (subprime to prime) | FICO matters but non-linearly in MCA — tiers capture that |
| `receivables_tier` | Monthly volume tier (micro → enterprise) | Sets the advance sizing context |
| `receivables_per_employee` | Monthly revenue per headcount | Revenue efficiency / business quality proxy |

---

## 🚦 Hard-Decline Rules (Applied at Ingestion)

Removed from the pipeline entirely — not scored, but tracked in `hard_declined_leads` table:

| Rule | Threshold | Rationale |
|---|---|---|
| Industry Risk Tier D | `Cannabis`, `Gambling`, `Firearms` | Most lenders won't touch regardless of financials |
| Time in Business | < 4 months | Near-universal decline across lenders |
| Monthly Receivables | < $5,000/mo | Too small to service any advance |

---

## 📁 Project Structure

```
mca-lead-scoring/
├── main.py                             # Pipeline orchestrator (CLI)
├── requirements.txt
├── pytest.ini
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── README.md
│
├── configs/
│   └── pipeline.yaml                   # All config: paths, thresholds, features, model params
│
├── data/
│   ├── raw/
│   │   ├── generate_mca_leads.py       # Synthetic MCA lead generator (3,000 merchants)
│   │   └── mca_leads.csv
│   ├── processed/
│   │   └── mca_leads_cleaned.csv       # Post-ingestion + hard-decline filtered
│   └── output/
│       ├── mca_leads_scored.csv        # Final scored output, sorted by fund_probability
│       ├── model.pkl                   # Serialized sklearn Pipeline
│       ├── metrics.json                # Evaluation metrics
│       └── mca_leads.db               # SQLite: raw_leads, hard_declined_leads, scored_leads
│
├── src/
│   ├── ingestion/
│   │   └── loader.py                   # MCAIngestionPipeline (validate, dedup, hard-decline)
│   ├── features/
│   │   └── engineer.py                 # MCAFeatureEngineer (9 domain features)
│   ├── models/
│   │   ├── trainer.py                  # MCALeadScoringTrainer (train, evaluate, save)
│   │   └── scorer.py                   # MCALeadScorer (inference, tier assignment)
│   ├── api/
│   │   └── app.py                      # FastAPI (POST /score, GET /leads/top, /leads/stats)
│   └── utils/
│       ├── config.py                   # PipelineConfig (typed YAML wrapper)
│       └── logger.py                   # Structured logging
│
├── tests/
│   └── test_all.py                     # 19 tests: ingestion, features, model, scorer
│
└── logs/
    └── pipeline_YYYYMMDD.log
```

---

## ⚡ Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/yourhandle/mca-lead-scoring.git
cd mca-lead-scoring
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python data/raw/generate_mca_leads.py
# ✓ Generated 3,075 MCA leads → data/raw/mca_leads.csv
# Funded: 81.2% base rate
# Avg monthly receivables: $72,459
```

### 3. Run Full Pipeline

```bash
python main.py --full
```

```
MCA LEAD SCORING ENGINE — TRAINING PIPELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Ingestion COMPLETE — 2,539 qualified leads (461 hard-declined removed)
Feature Engineering: 9 derived features added
Train/test: 2,031 / 508
Best CV AUC: 0.9650
  ROC-AUC  : 0.9713
  F1 Score : 0.9781
  Precision: 0.9611
  Recall   : 0.9958
Model saved → data/output/model.pkl

Tiers — Fundable: 2,354  Review: 55  Decline: 130
Scored CSV → data/output/mca_leads_scored.csv
```

### 4. Other Modes

```bash
python main.py --train    # Train only
python main.py --score    # Score only
python main.py --api      # Start FastAPI at http://localhost:8000
```

### 5. Score a Lead via API

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "leads": [{
      "lead_id": "MCA99001",
      "business_name": "Sunrise Diner LLC",
      "industry": "Restaurant / Food Service",
      "state": "FL",
      "time_in_business_months": 42,
      "monthly_gross_receivables": 52000,
      "avg_daily_balance": 7200,
      "nsf_count_3mo": 1,
      "negative_balance_days_mo": 2,
      "bank_statement_months": 3,
      "owner_fico": 635,
      "prior_mca_count": 1,
      "current_mca_balance": 12000,
      "mca_position": 2,
      "prior_default_flag": 0,
      "is_renewal": 0,
      "advance_amount_requested": 50000,
      "advance_amount_qualifying": 47000,
      "urgency_flag": 1
    }]
  }'
```

**Response:**
```json
{
  "scored": [{
    "lead_id": "MCA99001",
    "business_name": "Sunrise Diner LLC",
    "industry": "Restaurant / Food Service",
    "state": "FL",
    "monthly_gross_receivables": 52000,
    "owner_fico": 635,
    "fund_probability": 0.8741,
    "score_tier": "fundable",
    "underwriting_score": 0.6823
  }],
  "count": 1,
  "model_version": "1.0.0"
}
```

### 6. Portfolio Stats

```bash
curl http://localhost:8000/leads/stats
```

```json
{
  "total_leads": 2539,
  "tier_breakdown": {"fundable": 2354, "review": 55, "decline": 130},
  "avg_fund_probability": 0.8812,
  "avg_monthly_receivables": 72459,
  "avg_owner_fico": 611.3
}
```

### 7. Run Tests

```bash
pytest
# 19 passed in 30s — ingestion, features, model, scorer all covered
```

---

## 🔧 Key Config (configs/pipeline.yaml)

```yaml
scoring:
  tier_thresholds:
    fundable: 0.65   # Submit to funders immediately
    review:   0.40   # Needs UW review / additional docs
    decline:  0.0    # Do not submit

model:
  n_iter:  25        # RandomizedSearchCV iterations
  cv_folds: 5
  scoring: "roc_auc" # Optimizes for class-imbalanced data
```

All thresholds, feature lists, revenue bins, FICO brackets, and model hyperparameter
grids are centralized in `configs/pipeline.yaml` — no hardcoded values in logic files.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Data | Pandas 2.x, NumPy |
| ML | Scikit-learn (GBM, RandomizedSearchCV, ColumnTransformer) |
| API | FastAPI + Uvicorn |
| Storage | SQLite (3 tables: raw, declined, scored) |
| Config | YAML (PyYAML) |
| Testing | pytest + pytest-cov (19 tests, 72% coverage) |

---

## 📤 Sample Output (mca_leads_scored.csv)

| lead_id | business_name | industry | monthly_gross_receivables | owner_fico | mca_position | fund_probability | score_tier |
|---|---|---|---|---|---|---|---|
| MCA00892 | Merchant #892 | Healthcare / Medical | $94,000 | 712 | 1 | 0.9976 | **fundable** |
| MCA00214 | Merchant #214 | Restaurant / Food Service | $61,000 | 588 | 1 | 0.9941 | **fundable** |
| MCA00517 | Merchant #517 | Construction / Contractor | $38,000 | 601 | 2 | 0.5312 | **review** |
| MCA00033 | Merchant #33 | Staffing Agency | $22,000 | 540 | 3 | 0.1823 | decline |

---

## 💡 Why This Matters

Real MCA desks operate on thin margins and tight timelines. A rep who calls 10 files
randomly will fund 2–3. A rep who works this scored list top-down will fund 6–7 of the
first 10. That's the difference between a break-even ISO and a profitable one.

The architecture plugs directly into a real CRM (HubSpot, Salesforce, Centrex) by
replacing the CSV loader with an API connector — ML and scoring layers are unchanged.

---

## 📈 Roadmap

- [ ] SHAP per-lead explanations ("why is this a decline?")
- [ ] Lender-specific scoring models (different appetite per funder)
- [ ] Streamlit deal review dashboard
- [ ] Automated renewal detection + outreach trigger
- [ ] Docker + Vultr deployment config
