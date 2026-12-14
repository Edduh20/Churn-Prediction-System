# Customer Churn Prediction, Segmentation and CLV

## Overview
This project predicts which telecom customers are likely to churn, groups customers into four behavioral segments and estimates each customer's lifetime value (CLV). The three results are combined into a recommended action per customer, so retention effort goes where it pays off instead of being spread evenly.

Everything runs from one training pipeline. The saved models are served through a Streamlit console (single customer and batch scoring) and a FastAPI service.

## Problem Statement
A telecom company is losing customers and has a limited retention budget. Three questions:
1. Which customers are likely to churn?
2. What kinds of customers does the company have and how do they behave?
3. Which customers are worth the most and so where should retention spend go?

## Dataset
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle). 7,043 customers and 21 columns covering demographics, subscribed services, contract and billing details and whether the customer churned. About 26.5% of customers churned.

## Methodology

**1. Ingestion and Validation**: load the CSV and check that the required columns exist. Null counts and duplicate rows are logged on every run.

**2. Churn Model**: the model uses 13 columns: tenure, monthly charges, contract, payment method, internet service, phone service, multiple lines and six internet add-ons.
- Numeric columns: median imputation and standard scaling. Categorical columns: one-hot encoding.
- Four pipelines (Logistic Regression, KNN, Random Forest, XGBoost), each with preprocessing inside the pipeline.
- The best model is chosen by **recall**, because missing a churner costs more than a wasted retention offer. Logistic Regression (class-weighted) won.

**3. Evaluation**: classification report, confusion matrix, ROC curve and precision-recall curve on the held-out 1,409 customers.

**4. Segmentation**: KMeans with k = 4 on three scaled inputs: tenure, monthly charges and `service_count` (add-on services used, plus one for internet). k was checked with elbow and silhouette plots over k = 2 to 8. Silhouette score at k = 4: 0.427.

**5. Customer Lifetime Value**
- Churn probabilities come from 5-fold cross-validation with an unweighted copy of the model. Each customer is scored by a model that never saw them.
- Expected months = 1 / churn probability, capped at 60 months. **CLV = monthly charges x expected months.**

**6. Risk Tiers and Actions**: churn probability maps to Low (under 15%), Medium (15% to 30%) or High (30% and above). Each segment carries a recommended action.

## Key Results

**Churn model comparison (test set)**

| Model | Recall | Accuracy |
|---|---|---|
| **Logistic Regression** | **0.81** | 75.4% |
| XGBoost | 0.71 | 76.1% |
| KNN | 0.51 | 77.4% |
| Random Forest | 0.47 | 77.8% |

Final model: accuracy 75.4%, precision 0.52, recall 0.81, F1 0.63. It catches about 301 of the 373 churners in the test set and roughly one in two flagged customers does churn.

**Segments**

| Segment | Customers | Avg tenure (months) | Avg monthly ($) | Actual churn |
|---|---|---|---|---|
| Premium loyalists | 2,152 | 57 | 91 | 16% |
| At-risk high-spend newcomers | 2,410 | 15 | 77 | 47% |
| New low-engagement | 1,509 | 10 | 29 | 24% |
| Loyal budget basics | 972 | 54 | 30 | 4% |

**CLV by segment**

| Segment | Avg predicted churn | Avg CLV | Share of total CLV | Recommended action |
|---|---|---|---|---|
| Premium loyalists | 0.14 | $1,824 | 66.4% | Protect and reward (early access, loyalty perks) |
| Loyal budget basics | 0.04 | $1,120 | 18.4% | No action needed |
| At-risk high-spend newcomers | 0.49 | $233 | 9.5% | Low-cost retention offer (e.g. move to a one-year contract) |
| New low-engagement | 0.22 | $222 | 5.7% | Low-cost onboarding nudges only |

Predicted churn stays within about 0.02 of the actual rate in every segment, so the probabilities behind the CLV are well calibrated.

## Recommendation
Protect the **Premium loyalists**: they are 31% of customers but hold two thirds of the lifetime value. Put the retention budget into the **At-risk high-spend newcomers**, where nearly half of customers churn within the observed period and use a low-cost offer such as moving them to a one-year contract. **Loyal budget basics** need no action and **New low-engagement** customers get light onboarding nudges only.

## Limitations
- CLV is a rough estimate: it assumes constant spend and no discount rate, so use it to compare customers and segments, not as an exact dollar figure.
- The risk-tier cut-offs (15% and 30%) are judgment calls and were not tuned.
- The model uses 13 fields to keep the input form short. An earlier 19-column version reached a recall of 0.83, so the shorter form costs about two points of recall.
- Recommended actions are hypotheses to test, not proven results.

## The App
- **Single Customer**: enter 13 fields (dependent fields lock automatically, for example Multiple lines when there is no phone service) and see the churn gauge, risk tier, segment, estimated CLV and recommended action.
- **Batch Upload**: upload a CSV or XLSX, get a prioritized table, the segment mix, CLV at risk and a download. Rows with blank fields are skipped and counted.
- **Test Data**: example customers for each risk tier and a ready-made test file.
- **How it works**: a plain-language explanation of the model and its limits.


## Tech Stack
`pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `plotly`, `streamlit`, `fastapi`, `joblib`

## Project Structure
```text
├── api/                           # FastAPI service
├── app/                           # Streamlit app
├── artifacts/                     # Scaler, segment names and actions, CLV config
├── data/
│   └── processed/                 # Customer table with segments and CLV
├── logs/
├── models/                        # Churn model, KMeans model, CLV model
├── notebooks/                     # EDA, modelling, segmentation and CLV notebooks
├── reports/
│   └── figures/                   # Confusion matrix, ROC, elbow, segment share charts
└── src/
    ├── data_ingestion/
    ├── data_validation/
    ├── data_transformation/
    ├── model_training/
    ├── model_evaluation/
    ├── segmentation/
    ├── clv/
    ├── prediction/                # Scoring used by the app and the API
    ├── pipelines/                 # Pipeline entry point
    └── utils/                     # Logger, custom exception, helpers
```

## How to Run

Run every command from the project root, because the paths in the code are relative.

```bash
# Set up the environment
conda create -n churn python=3.11
conda activate churn
pip install -r requirements.txt

# Run the full pipeline (trains the models and saves every file the app needs)
python -m src.pipelines.training_pipeline

# Launch the Streamlit app
streamlit run app/app.py

# Launch the API
uvicorn api.app:app --reload
```

## Author
Edwin Chacha
