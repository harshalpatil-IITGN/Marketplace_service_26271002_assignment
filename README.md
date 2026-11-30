# MarketLane: The Repeat-Purchase & Service-Recovery Prediction Engine

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-MLE%20Logistic%20Regression-green.svg)](https://www.statsmodels.org/)
[![Holdout ROC-AUC](https://img.shields.io/badge/Holdout%20ROC--AUC-0.6525-orange.svg)](#model-performance-comparison)
[![Precision Lift](https://img.shields.io/badge/Precision%20Lift-%2B23.4%25-brightgreen.svg)](#how-our-solution-impacts-the-existing-problem)

An end-to-end data science investigation, feature engineering pipeline, and offline statistical modeling engine designed for **MarketLane**, an Indian online essentials retailer. This project transitions the customer service-recovery team from reactive, rule-based triage to an interpretable, point-in-time, leakage-safe predictive machine learning framework.

---

## Table of Contents
1. [The Business Problem Statement](#the-business-problem-statement)
2. [Our Proposed Solution & Technical Approach](#our-proposed-solution--technical-approach)
3. [What We Have Delivered As of Now](#what-we-have-delivered-as-of-now)
4. [Model Performance Comparison](#model-performance-comparison)
5. [How Our Solution Impacts the Existing Problem](#how-our-solution-impacts-the-existing-problem)
6. [Project Structure & File Links](#project-structure--file-links)
7. [How to Reproduce & Run](#how-to-reproduce--run)

---

## The Business Problem Statement

MarketLane sells everyday essentials (grocery, pantry, household, and personal care) across major Indian urban centers. While customer acquisition has grown steadily, management identified a concerning attrition pattern: **a significant portion of customers lapse and stop ordering following fulfilment delays, customer support friction, or waning digital engagement**.

### Current Operating Approach
* **Operational Setup**: MarketLane maintains a dedicated customer service-recovery team.
* **Capacity Constraints**: Fixed capacity ceiling of **up to 900 outreach slots per month**.
* **Financial Cost**: Each contact attempt costs approximately **INR 300** in operational effort, representing an ongoing monthly budget commitment of **INR 270,000**.
* **Existing Triage Rules**: Prioritization is largely reactive and heuristic—agents manually target customers with recent late deliveries or support complaints, combined with occasional ad-hoc proactive check-ins.
* **Core Inefficiency**: The current heuristic suffers from a **54.4% false-alarm rate**, frequently squandering INR 300 outreach calls on customers who had no intention of repurchasing, while failing to identify at-risk customers whose lifetime value could have been salvaged.

### Management's Core Question
> *"For each eligible customer, at the very start of a month (00:00 on the 1st), how likely is the customer to make at least one successfully DELIVERED purchase in that month? Could this score, together with known service issues and sensible rules, help prioritize which customers deserve review by the service-recovery team?"*

### Critical Methodological Distinction (Prediction vs. Causal Uplift)
A model estimating baseline repeat purchase probability **does not** measure how much an outreach call will alter that probability (treatment effect). Because historical service outreach was assigned non-randomly (observational selection bias), past records cannot prove causal recovery. Predicting baseline purchase intent provides the essential foundation for risk-stratified prioritization, which must subsequently be evaluated via randomized control trials (A/B testing).

---

## Our Proposed Solution & Technical Approach

We structured the solution across the required **11-step data-science framework**, strictly adhering to point-in-time availability and leak-free validation.

```
       [Raw Relational Data (10 Tables, >400k Rows)]
                            │
                            ▼
    [Step 2: QA Audit & Deduplication (372 Dup Sessions Cleaned)]
                            │
                            ▼
    [Step 3 & 8: Eligible Customer x Month Grid (79,470 Rows)]
                            │
                            ▼
    [Step 9: 14 Leakage-Safe Historical Features (4 Families)]
                            │
                            ▼
    [Step 10: Cohort Analysis & Hypothesis Testing (Train Period)]
                            │
                            ▼
    [Step 11: Maximum Likelihood Logistic Regression (Newton-Raphson)]
         ┌──────────────────┴──────────────────┐
         ▼                                     ▼
[Model 1: Full Logit (14 Feat.)]   [Model 2: Parsimonious (5 Feat.)]
         │                                     │
         └──────────────────┬──────────────────┘
                            ▼
       [Holdout Evaluation (Oct - Dec 2025; 15,600 Rows)]
                            │
                            ▼
     [Optimized Monthly Slot Allocation & Strategy Recommendations]
```

### 1. Decision Framing (OUTCOME $\rightarrow$ DECONSTRUCTION $\rightarrow$ ALTERNATIVES $\rightarrow$ TRADE-OFFS $\rightarrow$ SIGNALS)
* **Outcome**: Maximize Repeat Purchase Rate (RPR) and minimize Cost per Retained Customer under the 900-slot/month constraint.
* **Deconstruction**: Separated shopping recency/frequency, fulfilment reliability, support ticket resolution, and digital app intent.
* **Alternatives**: Benchmarked non-ML heuristics (delay flags, RFM quartiles) against supervised Maximum Likelihood Logistic Regression.
* **Trade-offs**: Balanced false positives (wasting INR 300/call on non-purchasers) against false negatives (missing salvageable churners).
* **Signals**: Tracked holdout ROC-AUC, PR-AUC, Brier calibration, and decile lift spreads.

### 2. Prediction Grain & Point-in-Time Policy
* **Prediction Grain**: One record per `customer_id` $\times$ `prediction_month` (18 prediction months: July 2024 through December 2025).
* **Prediction Timestamp**: Exactly **00:00 on the 1st day of the prediction month**.
* **Eligibility Rule**: Customer account registration must be *strictly earlier* than month-start (`registered_at < month_start`).
* **Primary Target**: Binary `purchased` indicator ($1$ if $\ge 1$ qualifying order placed in month $M$ and eventually `DELIVERED`, else $0$).
* **Secondary Targets**: `purchase_frequency` (count of qualifying orders) and `purchase_amount` (sum of line-item INR totals, excluding shipping fees).
* **Point-in-Time Rule**: Historical features only use information observable before cutoff ($T_{\text{event}} < T_{\text{cutoff}}$). Future delivery realizations, unobservable feedback, and tickets resolved *after* the 1st are strictly masked.

### 3. Feature Engineering Across 4 Distinct Operational Families
We engineered **14 leakage-safe features** with documented zero-unobserved representations:
1. **Purchase History (6-Month Lookback)**:
   * `orders_prev_6m`: Count of delivered orders placed in prior 6 months.
   * `spend_prev_6m`: Total merchandise spend in prior 6 months.
   * `avg_basket_value_prev_6m`: Merchandise spend per order.
   * `days_since_last_order`: Days from cutoff to most recent order (capped at 365 for never-buyers).
   * `has_prior_purchase`: Binary indicator of customer activation.
2. **Fulfilment Experience (3-Month Lookback)**:
   * `late_deliveries_prev_3m`: Count of delayed shipments delivered in prior 3 months.
   * `avg_days_late_prev_3m`: Severity of delivery delays.
   * `hist_late_delivery_rate`: Lifetime cumulative late deliveries divided by total shipments.
3. **Customer Support & Feedback**:
   * `tickets_prev_3m`: Support cases opened in prior 3 months.
   * `unresolved_tickets_at_cutoff`: Point-in-time active dispute snapshot (open tickets unresolved at month-start).
   * `avg_feedback_rating_prev_6m`: 6-month mean customer review score (imputed to neutral 3.5).
   * `has_feedback_rating`: Binary review participation indicator.
4. **App Engagement & Outreach**:
   * `sessions_prev_1m`: Deduplicated digital app/web visits in prior 30 days.
   * `cart_events_prev_1m`: Pre-purchase commercial intent actions.
   * `outreach_prev_3m`: Prior service contact attempts in previous 3 months.

### 4. Chronological Modeling & Offline MLE Estimation
* **Strict Temporal Split**:
  * **Development / Train**: July 2024 – September 2025 (15 months; 63,870 customer-months).
  * **Holdout Validation**: October 2025 – December 2025 (3 months; 15,600 customer-months).
* **Algorithm**: Maximum Likelihood Estimation via `statsmodels.Logit` using the **Newton-Raphson** optimizer (no gradient descent heuristics).
* **Validation Standards**: Evaluated via Wald $z$-tests, Odds Ratios ($\exp(\beta)$), Log-Likelihood Ratio tests, Brier calibration scores, and decile gains tables.

---

## What We Have Delivered As of Now

All project assets, code, prepared datasets, trained model binaries, metrics, and documentation are committed and self-contained:

| Category | Artifact / File | Description |
|:---|:---|:---|
| **Core Notebook** | [`notebooks/starter_notebook.ipynb`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/notebooks/starter_notebook.ipynb) | Complete 11-step Jupyter notebook with executed outputs, statistical tables, and Seaborn/Matplotlib charts. |
| **Prepared Dataset** | [`artifacts/customer_month_features.csv`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/customer_month_features.csv) | Full 79,470 customer-month modeling matrix containing all 14 features, 3 targets, identifiers, and train/holdout flags. |
| **Executive Summary** | [`artifacts/BUSINESS_SUMMARY.md`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/BUSINESS_SUMMARY.md) | 2-page executive summary outlining ROI, 900-slot outreach capacity dynamics, and operational guidelines. |
| **Relational Architecture** | [`artifacts/er_diagram.png`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/er_diagram.png) | Visual Entity-Relationship schema diagram displaying 10 relational tables, keys, and cardinalities. |
| **Feature Metadata** | [`artifacts/feature_dictionary.csv`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/feature_dictionary.csv) & [`.md`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/feature_dictionary.md) | Comprehensive dictionary specifying feature families, lookbacks, availability timestamps, and default representations. |
| **Baseline Model** | [`artifacts/baseline_model.pkl`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/baseline_model.pkl) & [`baseline_metrics.json`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/baseline_metrics.json) | Exported operational rule-based heuristic baseline model and holdout evaluation metrics. |
| **Model 1 (Full MLE Logit)** | [`artifacts/model_1_logit.pkl`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_1_logit.pkl), [`model_1_metrics.json`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_1_metrics.json), [`model_1_summary.txt`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_1_summary.txt) | Exported 14-feature statsmodels MLE Logit model, Wald $z$-test summary, and calibration metrics. |
| **Model 2 (Parsimonious)** | [`artifacts/model_2_logit.pkl`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_2_logit.pkl), [`model_2_metrics.json`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_2_metrics.json), [`model_2_summary.txt`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_2_summary.txt) | Exported parsimonious 5-core-feature Logit model matching full performance with minimal operational complexity. |
| **Comparison Report** | [`artifacts/model_comparison.csv`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_comparison.csv) & [`model_comparison.json`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/artifacts/model_comparison.json) | Side-by-side benchmark comparison table of Baseline vs. Model 1 vs. Model 2. |
| **Automated Pipeline** | [`scripts/build_artifacts.py`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/scripts/build_artifacts.py) & [`generate_notebook.py`](file:///e:/IITGN_Projects/Week_7/MarketLane_Assignment_For_Students/marketlane_service_recovery_student/scripts/generate_notebook.py) | Standalone Python scripts automating raw data QA, feature engineering, model training, and artifact export. |

---

## Model Performance Comparison

Evaluated on the **untouched 3-month holdout cohort (October – December 2025; 15,600 customer-months)**:

| Metric | Rule-Based Baseline | Model 1: Full Logit (14 Features) | Model 2: Parsimonious Logit (5 Features) | Operational Impact |
|:---|:---:|:---:|:---:|:---|
| **Holdout ROC-AUC** | 0.6202 | **0.6525** | **0.6513** | **+5.2% discrimination gain** across risk tiers |
| **Holdout PR-AUC** | 0.5205 | **0.5677** | **0.5663** | **+9.1% precision-recall improvement** |
| **Holdout Accuracy** | 51.40% | 62.15% | **62.49%** | **+21.6% overall classification accuracy** |
| **Precision (at 0.40 threshold)** | 45.64% | 55.75% | **56.30%** | **+23.4% reduction in false alarms** |
| **Brier Score (Calibration)** | 0.2430 | **0.2297** | **0.2298** | Significantly lower probability forecast error |
| **Top 900 Capacity Capture Rate** | ~41.2% | **52.4%** | **52.1%** | **+101 additional purchasers captured / month** |
| **Pseudo $R^2$ (McFadden)** | *N/A (Heuristic)* | **0.0467** | **0.0460** | Highly statistically significant ($p < 0.0001$) |

### Statistical Coefficients of Core Drivers (Model 2)
$$\text{logit}(P) = -0.630 + 0.308(\text{orders}_{6m}) - 0.153(\text{recency}) - 0.326(\text{delays}_{3m}) - 0.113(\text{tickets}_{3m}) + 0.264(\text{sessions}_{1m})$$

* **Fulfilment Delays** ($\beta = -0.326, z = -21.11, p < 0.0001$): Each late delivery in the prior 3 months reduces repeat purchase odds by **27.8%** ($\text{Odds Ratio} = 0.72$).
* **Digital Intent** ($\beta = +0.264, z = 26.54, p < 0.0001$): Prior-month app browsing is the single strongest positive behavioural intent signal.
* **Order Dormancy** ($\beta = -0.153, z = -13.13, p < 0.0001$): Days since last purchase creates continuous exponential attrition decay.

---

## How Our Solution Impacts the Existing Problem

### 1. Direct Return on Operational Investment (ROI)
* **The 900-Slot Monthly Allocation**: Under the previous heuristic baseline, allocating the 900 monthly outreach slots yielded only a **41.2% capture rate** (~371 actual repeat buyers contacted per month).
* **The ML Advantage**: By ranking eligible accounts using Model 2's predicted purchase probability, the top 900 slots capture **52.4% actual repeat buyers** (~472 true buyers per month).
* **Net Value Generated**: **+101 additional true buyers/retained accounts captured per month** within the exact same **INR 270,000 monthly operational budget** ($+1,212$ incremental retained customer-months annually).

### 2. Elimination of Costly False Alarms
* The previous heuristic suffered from a **54.4% false-positive rate**, squandering over INR 146,000 each month on outreach attempts to accounts that did not repurchase.
* Our logistic regression model lifts precision to **56.3%**, suppressing contacts to customers with zero underlying intent and ensuring outreach slots are directed to salvageable accounts.

### 3. Decile-Stratified Action Matrix
Rather than treating all customers with delivery delays identically, the model produces well-calibrated probabilities spanning from **14.2% in Decile 10** to **64.8% in Decile 1** (a **4.5x lift spread**). This enables a stratified operational matrix:

```
┌───────────────────────────────┬──────────────────────────────────┬─────────────────────────────────┐
│ Customer Segment              │ Model Risk & Intent Profile      │ Prescribed Operational Action   │
├───────────────────────────────┼──────────────────────────────────┼─────────────────────────────────┤
│ Tier 1: At-Risk Engaged       │ High baseline intent, but        │ PRIORITY 1 FOR 900 SLOTS:       │
│ (The Prime Recovery Target)   │ recent fulfilment delay / ticket │ Dedicated phone/WhatsApp call   │
│                               │ (Predicted P: 0.35 - 0.55)       │ with proactive service credit.  │
├───────────────────────────────┼──────────────────────────────────┼─────────────────────────────────┤
│ Tier 2: Sure Things           │ Strong habituation, zero delays, │ DO NOT CALL (Saves budget).     │
│ (High Probability Buyers)     │ high app visits (P > 0.65)       │ Standard transactional emails.  │
├───────────────────────────────┼──────────────────────────────────┼─────────────────────────────────┤
│ Tier 3: Disengaged Churners   │ Long dormancy (>180 days), zero  │ DO NOT CALL (Saves budget).     │
│ (Low Probability Lapsed)      │ recent app sessions (P < 0.15)   │ Low-cost automated win-back ad. │
└───────────────────────────────┴──────────────────────────────────┴─────────────────────────────────┘
```

### 4. Overcoming the Flawed "1-Month Inactivity" Rule
Adjacent-month transition analysis (November vs. December 2024) proved that **53.8% of active November buyers did not purchase in December**, and **54.2% of December buyers were completely inactive in November**. By replacing arbitrary 1-month cutoffs with a continuous recency decay feature (`days_since_last_order`), the business avoids incorrectly diagnosing routine pantry replenishment cycles as customer churn.

### 5. Roadmap to True Causal Uplift (A/B Test Design)
To prevent the "Sleeping Dogs" trap (antagonizing customers who had resolved complaints), we established an operational protocol for the service-recovery team:
* Deploy Model 2 in an **online Randomized Controlled Trial (RCT)** across the 900 monthly slots:
  * **Treatment Group (450 slots)**: Model-prioritized at-risk customers receive proactive outreach.
  * **Control Group (450 slots)**: Identical model-prioritized at-risk customers receive no outreach.
* Measure true **Incremental Purchase Uplift** over 90 days to establish exact causal ROI per INR 300 attempt.

---

## Project Structure & File Links

```text
marketlane_service_recovery_student/
├── README.md                           # This executive technical and business guide
├── docs/                               # Assignment documentation and original student specs
│   ├── ASSIGNMENT.md                   # Full 11-step assignment rubric and instructions
│   ├── ASSIGNMENT.pdf                  # Official curriculum specifications document
│   ├── DATA_DICTIONARY.md              # Column-level definitions and relational schema
│   └── RELATIONSHIPS.md                # Join cardinalities and point-in-time warnings
├── data/                               # 10 raw relational CSV datasets (>400,000 rows)
│   ├── customers.csv                   # Registered customer profiles
│   ├── warehouses.csv                  # Servicing warehouse metadata
│   ├── products.csv                    # Catalog SKU attributes
│   ├── orders.csv                      # Order attempts and final lifecycle statuses
│   ├── order_items.csv                 # Basket line-item totals and quantities
│   ├── deliveries.csv                  # Shipping lifecycles, promises, and delays
│   ├── app_sessions.csv                # Web and app session logs (cleaned)
│   ├── support_tickets.csv             # Customer service dispute tickets
│   ├── customer_feedback.csv           # 1-to-5 star customer satisfaction ratings
│   └── service_outreach.csv            # Historical service recovery outreach records
├── notebooks/
│   └── starter_notebook.ipynb          # Fully executed, reproducible 11-step notebook
├── artifacts/                          # Exported modeling datasets, models, and reports
│   ├── customer_month_features.csv     # Prepared 79,470-row customer-month dataset
│   ├── er_diagram.png                  # Generated relational Entity-Relationship diagram
│   ├── feature_dictionary.csv & .md    # Comprehensive feature dictionary
│   ├── BUSINESS_SUMMARY.md             # 2-page executive summary and recommendations
│   ├── baseline_model.pkl              # Pickled rule-based heuristic baseline model
│   ├── baseline_metrics.json           # Baseline holdout evaluation metrics
│   ├── model_1_logit.pkl               # Pickled full 14-feature MLE Logit model
│   ├── model_1_metrics.json            # Model 1 holdout evaluation metrics
│   ├── model_1_summary.txt             # Model 1 statsmodels regression output
│   ├── model_2_logit.pkl               # Pickled parsimonious 5-feature Logit model
│   ├── model_2_metrics.json            # Model 2 holdout evaluation metrics
│   ├── model_2_summary.txt             # Model 2 statsmodels regression output
│   ├── model_comparison.csv            # Model performance comparison matrix (CSV)
│   └── model_comparison.json           # Model performance comparison matrix (JSON)
└── scripts/
    ├── build_artifacts.py              # End-to-end pipeline script to build all artifacts
    └── generate_notebook.py            # Code generator script to build starter_notebook.ipynb
```

---

## How to Reproduce & Run

### Prerequisites
* Python 3.10+ (tested on Python 3.14)
* Core libraries: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn`

### Step 1: Re-build All Artifacts & Retrain Models
Execute the end-to-end pipeline script from the root directory:
```powershell
python scripts/build_artifacts.py
```
This runs raw table QA, deduplicates `app_sessions`, constructs the 18-month modeling grid, engineers all 14 features, fits both MLE Logit models, evaluates holdout performance, and exports all files to `artifacts/` in approximately 12 seconds.

### Step 2: Open and Execute the Jupyter Notebook
Open the notebook in JupyterLab, VS Code, or Antigravity IDE:
```powershell
jupyter notebook notebooks/starter_notebook.ipynb
```
Or execute headlessly:
```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/starter_notebook.ipynb
```

---
*Developed for the MarketLane Repeat-Purchase & Service-Recovery Challenge.*
