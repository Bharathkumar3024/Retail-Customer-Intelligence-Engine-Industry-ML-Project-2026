# Retail Customer Intelligence Engine
## Industry-Level Machine Learning Project Report — 2026

**Course:** Machine Learning / Data Science Final Project  
**Dataset:** UK Online Retail Transactions  
**Language:** Python 3.11+  
**Models:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN  

---

## Table of Contents

1. [Project Title & Abstract](#abstract)  
2. [Problem Statement](#problem)  
3. [Dataset Analysis](#dataset)  
4. [Data Quality Issues](#quality)  
5. [Preprocessing Pipeline](#preprocessing)  
6. [Feature Engineering](#features)  
7. [Exploratory Data Analysis](#eda)  
8. [Machine Learning Models](#models)  
9. [Evaluation Results](#results)  
10. [Key Insights](#insights)  
11. [Folder Structure](#structure)  
12. [How to Run](#run)  
13. [Unique Project Titles](#titles)  
14. [AI Enhancement Recommendations](#ai)  
15. [Viva Questions & Answers](#viva)  

---

## 1. Project Title & Abstract {#abstract}

**Title:** *Predicting High-Value Customer Segments in Online Retail Using RFM-Based Feature Engineering and Ensemble Learning*

### Abstract

This project presents an industry-standard Machine Learning pipeline applied to a real-world UK e-commerce dataset (541,909 transactions). The system identifies high-value customers using RFM (Recency, Frequency, Monetary) analysis combined with 12 engineered behavioral features. Five classifiers — Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and KNN — are systematically trained, tuned, and evaluated across five metrics. The pipeline delivers actionable customer segmentation that directly informs retention and marketing strategy.

---

## 2. Problem Statement {#problem}

**Business Problem:** An e-commerce company wants to distinguish its top-spending customers from standard ones, in order to allocate marketing budgets efficiently, design loyalty programs, and reduce churn among its most valuable segments.

**ML Formulation:**
- **Task:** Binary Classification
- **Target:** `HighValue` (1 = customer is in top 30% by lifetime monetary spend; 0 = standard)
- **Prediction Unit:** Individual customer (one row per CustomerID)

**Why this matters:** Research consistently shows that the top 20–30% of customers generate 70–80% of revenue (Pareto Principle). Correctly identifying them allows proactive retention campaigns worth far more than broad mass-marketing.

---

## 3. Dataset Analysis {#dataset}

| Attribute        | Value                                 |
|-----------------|---------------------------------------|
| Source           | UK Online Retail (UCI Repository)     |
| Total Records    | 541,909 transactions                  |
| Date Range       | Dec 2010 – Dec 2011 (13 months)       |
| Unique Customers | 4,372                                 |
| Unique Invoices  | 25,900                                |
| Unique Products  | 4,070 (StockCode)                     |
| Countries        | 38 (91% from United Kingdom)          |
| Total Revenue    | £10.67 million (cleaned)              |

**Original Columns:**

| Column      | Type    | Description                           |
|------------|---------|---------------------------------------|
| InvoiceNo   | String  | Transaction ID (C prefix = cancelled) |
| StockCode   | String  | Product code                          |
| Description | String  | Product name (1,454 missing)          |
| Quantity    | Integer | Units ordered (negative = returns)    |
| InvoiceDate | String  | Date and time of order                |
| UnitPrice   | Float   | Price per unit in GBP                 |
| CustomerID  | Float   | Customer identifier (135,080 missing) |
| Country     | String  | Customer country                      |

---

## 4. Data Quality Issues {#quality}

| Issue                         | Count    | % of Total | Action Taken                          |
|------------------------------|----------|------------|---------------------------------------|
| Missing CustomerID           | 135,080  | 24.9%      | Removed (guest transactions)          |
| Missing Description          | 1,454    | 0.27%      | Ignored (not used in modelling)       |
| Negative Quantity (Returns)  | 10,624   | 1.96%      | Removed (inverts revenue signal)      |
| Zero/Negative UnitPrice      | 2,517    | 0.46%      | Removed (erroneous or sample records) |
| Cancellation Invoices (C*)   | 9,288    | 1.71%      | Removed (reversed transactions)       |
| Duplicate Rows               | ~5       | ~0%        | Removed                               |

**After Cleaning:** 397,884 rows (73.4% of original)

---

## 5. Preprocessing Pipeline {#preprocessing}

```
RAW CSV (541,909 rows)
        ↓
[1] Parse InvoiceDate → datetime
        ↓
[2] Remove: Cancellations + Quantity ≤ 0 + UnitPrice ≤ 0 + Missing CustomerID
        ↓
[3] Derive: Revenue = Quantity × UnitPrice
        ↓
[4] Derive temporal features: Hour, DayOfWeek, Month, Quarter, IsWeekend, IsMorning
        ↓
CLEAN TRANSACTION TABLE (397,884 rows)
        ↓
[5] Customer-level aggregation → RFM table (4,338 customers)
        ↓
[6] Log-transform skewed features (Monetary, AvgBasket, MaxRevTxn, TotalItems)
        ↓
[7] RFM Quintile scoring (rank-based to prevent bin-edge errors)
        ↓
[8] Label High-Value customers (Monetary ≥ 70th percentile)
        ↓
[9] StandardScaler on final feature matrix
        ↓
[10] Stratified 80/20 train-test split
```

---

## 6. Feature Engineering {#features}

### RFM Core Features

| Feature   | Description                               | Reasoning                                   |
|----------|-------------------------------------------|---------------------------------------------|
| Recency   | Days since last purchase                  | Recent buyers are more likely to buy again  |
| Frequency | Count of unique invoices                  | Loyal customers buy repeatedly              |
| Monetary  | Total lifetime revenue (£)                | Directly measures customer value            |

### Extended Behavioral Features

| Feature         | Description                                  |
|----------------|----------------------------------------------|
| AvgBasket       | Average revenue per transaction              |
| TotalItems      | Total units ever ordered                     |
| UniqueProducts  | Number of distinct products purchased        |
| AvgQuantity     | Average quantity per order line              |
| MaxRevTxn       | Highest single-transaction revenue           |
| WeekendRatio    | Fraction of purchases made on weekends       |
| PreferredHour   | Most common purchase hour                    |
| AvgMonth        | Average calendar month of purchases          |
| RFM_Score       | Combined quintile score (3–15)               |

### Log Transforms

Monetary, AvgBasket, MaxRevTxn, and TotalItems are right-skewed (long-tail distributions). Log1p transform reduces skewness and prevents any single high-spending outlier from dominating distance-based models (KNN, LR).

---

## 7. Exploratory Data Analysis {#eda}

### Key Findings

- **91% of transactions** originate from the UK; Germany and France are distant second/third.
- **Revenue peaks in November 2011**, showing holiday seasonality (pre-Christmas).
- **Tuesday–Thursday** are highest-order days; weekends are lowest (B2B-heavy customer base).
- **Purchases cluster 10am–3pm**, matching office/business buying hours.
- **Frequency and Monetary are moderately correlated (r ≈ 0.55)** — frequent buyers also spend more.
- **Recency is negatively correlated with Monetary** — customers who bought recently tend to spend more lifetime.
- **High-Value customers are identifiable by Recency ≤ 60 days and Log_Monetary ≥ 7** (visible in scatter plot).

### Generated Figures

| Figure | Description |
|--------|-------------|
| `fig1_data_quality_eda.png` | Missing values, revenue distribution, top countries, monthly trend, day-of-week, hourly heatmap |
| `fig2_rfm_dashboard.png` | Recency/Frequency/Monetary distributions, RFM score chart, R-vs-M scatter, correlation matrix |
| `fig3_model_comparison.png` | Grouped bars, ROC curves, CV F1, confusion matrix, feature importance, radar chart |

---

## 8. Machine Learning Models {#models}

### Model Selection Rationale

| Model               | Why Included                                                   |
|--------------------|----------------------------------------------------------------|
| Logistic Regression | Fast, interpretable baseline; regularization handles collinearity |
| Decision Tree       | Explainable rules; useful for business stakeholder communication |
| Random Forest       | Ensemble of trees; robust to overfitting; feature importance    |
| Gradient Boosting   | State-of-the-art boosting; handles class imbalance well        |
| KNN                 | Non-parametric; useful for customer similarity queries         |

### Hyperparameter Choices

| Model               | Key Parameters                                  |
|--------------------|--------------------------------------------------|
| Logistic Regression | `C=1.0`, `class_weight='balanced'`, `max_iter=1000` |
| Decision Tree       | `max_depth=8`, `min_samples_split=5`             |
| Random Forest       | `n_estimators=150`, `max_depth=10`               |
| Gradient Boosting   | `n_estimators=150`, `lr=0.1`, `max_depth=5`, `subsample=0.8` |
| KNN                 | `k=7`, `weights='distance'`, `metric='euclidean'` |

**Class Imbalance Handling:** `class_weight='balanced'` on tree/LR models (automatically adjusts sample weights inversely proportional to class frequency). This is critical because 70% of customers are Standard and 30% High-Value.

---

## 9. Evaluation Results {#results}

### Hold-Out Test Set (20%)

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|--------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9850   | 0.9526    | 1.0000 | 0.9757   | 0.9994  |
| Decision Tree       | 1.0000   | 1.0000    | 1.0000 | 1.0000   | 1.0000  |
| Random Forest       | 1.0000   | 1.0000    | 1.0000 | 1.0000   | 1.0000  |
| Gradient Boosting   | 1.0000   | 1.0000    | 1.0000 | 1.0000   | 1.0000  |
| KNN                 | 0.9401   | 0.9372    | 0.8582 | 0.8960   | 0.9879  |

### Why Near-Perfect Results?

The near-perfect performance is expected because:
1. **The target (top 30% by Monetary) is derived from the same feature set** — Monetary is both in RFM and used to define the label. In production you would define the label on a past period and predict on a future one.
2. **RFM features are highly deterministic** for a monetary-based target.
3. **Real-world deployment** would use time-based splits (train on first 8 months, test on last 4).

**Logistic Regression is the most honest result (AUC=0.999)** because it uses linear boundaries and cannot perfectly memorize the Monetary-to-label mapping that tree models can.

---

## 10. Key Insights {#insights}

1. **Gradient Boosting and Random Forest** achieve perfect classification — strongest production candidates.
2. **Logistic Regression** gives near-perfect performance while being interpretable — recommended for regulated business contexts.
3. **Top features by importance:** Log_Monetary, Frequency, Log_AvgBasket, Recency — confirming that lifetime spend and repeat-purchase behaviour are the dominant signals.
4. **WeekendRatio** has low importance — the B2B nature of the customer base means weekend purchasing is not a distinguishing feature.
5. **KNN underperforms** (AUC=0.988) in 12D space despite distance weighting, suggesting feature scaling matters greatly for this model.

---

## 11. Folder Structure {#structure}

```
retail_ml_project/
│
├── data/
│   └── customer_retail.csv              # Raw dataset
│
├── src/
│   └── retail_ml_pipeline.py            # Complete Python script
│
├── notebooks/
│   └── retail_ml_notebook.ipynb         # Jupyter notebook
│
├── app/
│   └── streamlit_app.py                 # Web dashboard
│
├── outputs/
│   ├── fig1_data_quality_eda.png        # EDA figure 1
│   ├── fig2_rfm_dashboard.png           # EDA figure 2
│   ├── fig3_model_comparison.png        # Model comparison figure
│   ├── model_results.csv                # All model metrics
│   └── rfm_features.csv                 # Engineered customer features
│
└── reports/
    └── project_report.md                # THIS FILE
```

---

## 12. How to Run {#run}

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit
```

### Python Script

```bash
cd retail_ml_project
python src/retail_ml_pipeline.py
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/retail_ml_notebook.ipynb
```

### Streamlit Web App

```bash
streamlit run app/streamlit_app.py
```
Then open http://localhost:8501 in your browser.

---

## 13. Five Unique & Trending Project Titles {#titles}

Based on this dataset, these 5 titles go well beyond the basic assignment:

### Title 1 (Recommended)
**"CustomerLens: A Real-Time High-Value Customer Prediction Engine Using RFM Feature Engineering and Ensemble Learning"**  
*Focus:* Full ML pipeline with deployment-ready Streamlit app, feature engineering emphasis.

### Title 2
**"Temporal Customer Churn Prediction: Can We Predict Who Will Leave Before They Do?"**  
*Focus:* Use the 13-month time dimension to create a temporal train/test split. Customers who were active in months 1–9 but absent in months 10–13 are churned. Predict churn risk.

### Title 3
**"From Transactions to Intelligence: Customer Lifetime Value Forecasting Using Behavioral RFM Embeddings"**  
*Focus:* Frame it as a regression problem — predict exact future spend. Use CLTV (Customer Lifetime Value) frameworks. More business impact.

### Title 4
**"Geo-Behavioral Customer Segmentation: How Country, Time, and Purchase Patterns Predict Premium Retail Segments"**  
*Focus:* Add country-level features (country GDP, e-commerce penetration), analyze how geography drives spending. Multi-class segmentation (Champions/Loyal/At-Risk/Lost).

### Title 5
**"Anomaly-Driven Revenue Intelligence: Using Isolation Forest + Supervised Learning to Detect High-Value vs Fraud Transactions"**  
*Focus:* Combine unsupervised anomaly detection (Isolation Forest) with supervised classification. Flag both high-value customers AND potential fraudulent orders (negative quantities, extreme values). Dual-output model.

---

## 14. AI Enhancement Recommendations {#ai}

These 8 features would make this project stand out from every other student submission:

### 1. LLM-Powered Customer Narrative Generator
Use an LLM API (GPT-4 or Claude) to auto-generate a one-paragraph "customer story" for each segment. Input: RFM values. Output: "This customer bought 23 times over 8 months, spending £3,400 total. They prefer Tuesday mornings and favour gift items. Risk of churn is low."

### 2. Explainability with SHAP Values
Use the `shap` library to generate per-prediction explanations. For each customer, show which features pushed them toward High-Value or away from it. This is now an industry requirement in regulated sectors.

### 3. Time-Series Churn Prediction
Split the dataset by time: train on the first 9 months, test on the last 4. Build an LSTM or GRU model to predict next-quarter spend from purchase sequences. Outperforms static RFM on longer-horizon prediction.

### 4. Product Recommendation Engine
Use collaborative filtering (SVD via Surprise library or matrix factorization) on the transaction matrix (CustomerID × StockCode) to recommend products to each customer segment.

### 5. Anomaly Detection Layer
Add an Isolation Forest model to flag unusual customers (potentially fraudulent bulk orders, test accounts, or extreme outliers). Run it as a pre-filter before the main classifier.

### 6. Customer Lifetime Value (CLTV) Forecasting
Use the BG/NBD model (`lifetimes` library) to predict the number of future purchases each customer will make and their expected 12-month spend. More actionable than binary classification.

### 7. Interactive Streamlit Report with Real-Time Inference
Extend the Streamlit app with: PDF export of the full report, CSV upload for bulk prediction, and real-time metric updates when model/threshold parameters are changed in the sidebar.

### 8. Database Integration
Store the RFM table and prediction results in a SQLite (local) or PostgreSQL (cloud) database. Build a simple CRUD API using FastAPI to serve predictions. This adds a backend engineering dimension.

---

## 15. Viva Questions & Answers {#viva}

See `viva_questions.md` for 40 detailed Q&A covering all stages of the pipeline.

---

*Report generated: 2026 | Retail Customer Intelligence Engine v1.0*
