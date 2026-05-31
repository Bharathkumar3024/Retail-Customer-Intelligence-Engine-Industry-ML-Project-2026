"""
================================================================================
  RETAIL CUSTOMER INTELLIGENCE ENGINE
  Industry-Level Machine Learning Pipeline — 2026
  
  Title: Predicting High-Value Customer Segments Using RFM-Based
         Feature Engineering and Ensemble Learning
         
  Dataset: UK E-Commerce Retail Transactions (541,909 records)
  Target: Binary Classification — High-Value vs Standard Customers
  Models: Logistic Regression, Decision Tree, Random Forest,
          Gradient Boosting, KNN
================================================================================

PROJECT STRUCTURE
-----------------
retail_ml_project/
├── data/               → customer_retail.csv
├── src/                → THIS FILE
├── outputs/            → Figures, CSVs
├── notebooks/          → Jupyter Notebook
├── app/                → Streamlit Web App
└── reports/            → Project Report, PPT Content

AUTHOR  : Generated via Anthropic Claude
VERSION : 1.0.0  |  2026
================================================================================
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0. IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, ConfusionMatrixDisplay,
    classification_report
)

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
CONFIG = {
    "DATA_PATH":     "data/customer_retail.csv",
    "OUTPUT_PATH":   "outputs/",
    "RANDOM_STATE":  42,
    "TEST_SIZE":     0.20,
    "CV_FOLDS":      5,
    "HIGH_VALUE_PCT": 0.70,    # Top 30% by Monetary = High-Value
    "DPI":           150,
}
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#44BBA4', '#6B4226']
os.makedirs(CONFIG["OUTPUT_PATH"], exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 2. DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load raw retail transaction data."""
    df = pd.read_csv(path, encoding='unicode_escape')
    df['InvoiceDate'] = pd.to_datetime(
        df['InvoiceDate'], dayfirst=True, errors='coerce'
    )
    print(f"[LOAD] Rows: {len(df):,}  Columns: {df.shape[1]}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. DATA QUALITY REPORT
# ──────────────────────────────────────────────────────────────────────────────
def data_quality_report(df: pd.DataFrame) -> dict:
    """
    Generate a structured data quality report.
    Returns a dict with quality issues found.
    """
    report = {}
    report['total_rows']        = len(df)
    report['total_columns']     = df.shape[1]
    report['missing_customer']  = df['CustomerID'].isna().sum()
    report['missing_desc']      = df['Description'].isna().sum()
    report['neg_quantity']      = (df['Quantity'] < 0).sum()
    report['zero_price']        = (df['UnitPrice'] <= 0).sum()
    report['cancellations']     = df['InvoiceNo'].astype(str).str.startswith('C').sum()
    report['date_nulls']        = df['InvoiceDate'].isna().sum()
    report['duplicate_rows']    = df.duplicated().sum()
    report['unique_countries']  = df['Country'].nunique()
    report['unique_customers']  = df['CustomerID'].nunique()
    report['unique_invoices']   = df['InvoiceNo'].nunique()
    report['unique_products']   = df['StockCode'].nunique()
    report['date_range']        = f"{df['InvoiceDate'].min()} → {df['InvoiceDate'].max()}"

    print("\n[DATA QUALITY REPORT]")
    for k, v in report.items():
        print(f"  {k:<28}: {v}")
    return report


# ──────────────────────────────────────────────────────────────────────────────
# 4. ADVANCED PREPROCESSING
# ──────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Step-by-step data cleaning:
      1. Remove returns/cancellations (Quantity < 0, InvoiceNo starts with C)
      2. Remove zero/negative unit prices
      3. Drop rows with missing CustomerID (unlinkable transactions)
      4. Derive temporal features
      5. Compute Revenue per line
    """
    df = df.copy()

    # Step 1: Remove returns
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[df['Quantity'] > 0]

    # Step 2: Remove bad prices
    df = df[df['UnitPrice'] > 0]

    # Step 3: Remove guest transactions
    df = df[df['CustomerID'].notna()]

    # Step 4: Temporal features
    df['Hour']       = df['InvoiceDate'].dt.hour
    df['DayOfWeek']  = df['InvoiceDate'].dt.dayofweek   # 0=Monday
    df['Month']      = df['InvoiceDate'].dt.month
    df['Quarter']    = df['InvoiceDate'].dt.quarter
    df['IsWeekend']  = (df['DayOfWeek'] >= 5).astype(int)
    df['IsMorning']  = ((df['Hour'] >= 8) & (df['Hour'] < 12)).astype(int)
    df['IsAfternoon']= ((df['Hour'] >= 12) & (df['Hour'] < 17)).astype(int)

    # Step 5: Revenue
    df['Revenue'] = df['Quantity'] * df['UnitPrice']

    print(f"\n[PREPROCESS] Clean rows: {len(df):,}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 5. FEATURE ENGINEERING — RFM + BEHAVIORAL FEATURES
# ──────────────────────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build customer-level feature table with:
      - RFM: Recency, Frequency, Monetary
      - Basket analytics: AvgBasket, MaxRevTxn
      - Product diversity: UniqueProducts, UniqueCategories
      - Behavioral: WeekendRatio, PreferredHour
      - Log-transformed skewed features
      - RFM quintile scores
      - Target: HighValue (top 30% by Monetary)
    """
    snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    rfm = df.groupby('CustomerID').agg(
        Recency         = ('InvoiceDate',   lambda x: (snapshot - x.max()).days),
        Frequency       = ('InvoiceNo',     'nunique'),
        Monetary        = ('Revenue',       'sum'),
        AvgBasket       = ('Revenue',       'mean'),
        MedianBasket    = ('Revenue',       'median'),
        TotalItems      = ('Quantity',      'sum'),
        UniqueProducts  = ('StockCode',     'nunique'),
        AvgQuantity     = ('Quantity',      'mean'),
        MaxRevTxn       = ('Revenue',       'max'),
        NumCountries    = ('Country',       'nunique'),
        PreferredHour   = ('Hour',          lambda x: x.mode()[0]),
        WeekendRatio    = ('IsWeekend',     'mean'),
        MorningRatio    = ('IsMorning',     'mean'),
        AvgMonth        = ('Month',         'mean'),
        AvgDayOfWeek    = ('DayOfWeek',     'mean'),
    ).reset_index()

    # Log transform skewed monetray features
    for col in ['Monetary', 'AvgBasket', 'MaxRevTxn', 'TotalItems', 'MedianBasket']:
        rfm[f'Log_{col}'] = np.log1p(rfm[col])

    # RFM quintile scores using rank to avoid bin edge errors
    rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'),   q=5, labels=[5,4,3,2,1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'),  q=5, labels=[1,2,3,4,5])
    rfm['RFM_Score'] = (
        rfm['R_Score'].astype(int) +
        rfm['F_Score'].astype(int) +
        rfm['M_Score'].astype(int)
    )

    # Customer Segment Labels
    def segment(row):
        if row['RFM_Score'] >= 12:
            return 'Champions'
        elif row['RFM_Score'] >= 9:
            return 'Loyal'
        elif row['RFM_Score'] >= 6:
            return 'At Risk'
        else:
            return 'Lost'
    rfm['Segment'] = rfm.apply(segment, axis=1)

    # Binary target: High-Value = top 30% by Monetary
    threshold = rfm['Monetary'].quantile(CONFIG['HIGH_VALUE_PCT'])
    rfm['HighValue'] = (rfm['Monetary'] >= threshold).astype(int)

    print(f"\n[FEATURES] Customer records: {len(rfm):,}")
    print(f"  Feature columns: {rfm.shape[1]}")
    print(f"  High-Value customers: {rfm['HighValue'].sum()} ({rfm['HighValue'].mean()*100:.1f}%)")
    print(f"  Segments: {rfm['Segment'].value_counts().to_dict()}")
    return rfm


# ──────────────────────────────────────────────────────────────────────────────
# 6. EDA VISUALIZATIONS
# ──────────────────────────────────────────────────────────────────────────────
def eda_visualizations(df: pd.DataFrame, rfm: pd.DataFrame):
    """Generate 3 professional multi-panel EDA figures."""
    plt.style.use('seaborn-v0_8-darkgrid')

    # ── Figure 1: Data Quality & Distribution ─────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Data Quality & Distribution Dashboard',
                 fontsize=18, fontweight='bold', y=0.98)

    # Panel 1: Missing values
    raw_df = pd.read_csv(CONFIG['DATA_PATH'], encoding='unicode_escape')
    miss = raw_df.isnull().sum(); miss = miss[miss > 0]
    axes[0,0].barh(miss.index, miss.values, color=['#C73E1D','#F18F01'])
    axes[0,0].set_title('Missing Values per Column', fontweight='bold')
    for i, v in enumerate(miss.values):
        axes[0,0].text(v+500, i, f'{v:,}', va='center', fontsize=9)

    # Panel 2: Revenue distribution
    axes[0,1].hist(np.log1p(rfm['Monetary']), bins=45,
                   color='#2E86AB', edgecolor='white', alpha=0.85)
    axes[0,1].axvline(np.log1p(rfm['Monetary'].median()), color='red',
                      ls='--', lw=2, label='Median')
    axes[0,1].set_title('Customer Revenue Distribution (log)', fontweight='bold')
    axes[0,1].set_xlabel('Log(Total Revenue + 1)'); axes[0,1].legend()

    # Panel 3: Top countries
    tc = df.groupby('Country')['Revenue'].sum().nlargest(10)
    axes[0,2].barh(tc.index[::-1], tc.values[::-1]/1e3, color='#2E86AB')
    axes[0,2].set_title('Top 10 Countries by Revenue (£K)', fontweight='bold')
    axes[0,2].set_xlabel('Revenue (£K)')

    # Panel 4: Monthly revenue trend
    monthly = df.groupby(df['InvoiceDate'].dt.to_period('M'))['Revenue'].sum()
    idx = list(range(len(monthly))); v = monthly.values/1e3
    axes[1,0].plot(idx, v, marker='o', color='#A23B72', lw=2.5, markersize=5)
    axes[1,0].fill_between(idx, v, alpha=0.15, color='#A23B72')
    axes[1,0].set_title('Monthly Revenue Trend', fontweight='bold')
    axes[1,0].set_ylabel('Revenue (£K)'); axes[1,0].set_xlabel('Month Index')

    # Panel 5: Day of week
    dow_c = df['DayOfWeek'].value_counts().sort_index()
    labels = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][:len(dow_c)]
    axes[1,1].bar(labels, dow_c.values, color=COLORS[:len(dow_c)], edgecolor='white')
    axes[1,1].set_title('Orders by Day of Week', fontweight='bold')

    # Panel 6: Hour × Day heatmap
    h_dw = df.groupby(['DayOfWeek','Hour'])['Revenue'].sum().unstack(fill_value=0)
    sns.heatmap(h_dw, ax=axes[1,2], cmap='YlOrRd',
                cbar_kws={'label': 'Revenue (£)'})
    axes[1,2].set_title('Revenue Heatmap: Day × Hour', fontweight='bold')

    plt.tight_layout()
    p1 = os.path.join(CONFIG['OUTPUT_PATH'], 'fig1_data_quality_eda.png')
    plt.savefig(p1, dpi=CONFIG['DPI'], bbox_inches='tight')
    plt.close(); print(f"  Saved: {p1}")

    # ── Figure 2: RFM Intelligence ────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('RFM Customer Intelligence Dashboard',
                 fontsize=18, fontweight='bold')

    axes[0,0].hist(rfm['Recency'], bins=45, color='#F18F01',
                   edgecolor='white', alpha=0.85)
    axes[0,0].axvline(rfm['Recency'].median(), color='red', ls='--', lw=2,
                      label=f'Median={rfm["Recency"].median():.0f}d')
    axes[0,0].set_title('Recency Distribution', fontweight='bold')
    axes[0,0].set_xlabel('Days since last purchase'); axes[0,0].legend()

    axes[0,1].hist(rfm['Frequency'].clip(0,30), bins=30,
                   color='#44BBA4', edgecolor='white', alpha=0.85)
    axes[0,1].set_title('Purchase Frequency (clipped @30)', fontweight='bold')
    axes[0,1].set_xlabel('Unique Invoices')

    axes[0,2].hist(rfm['Log_Monetary'], bins=45, color='#2E86AB',
                   edgecolor='white', alpha=0.85)
    axes[0,2].set_title('Monetary Value (log scale)', fontweight='bold')

    rfm['RFM_Score'].value_counts().sort_index().plot(
        kind='bar', ax=axes[1,0], color='#A23B72', edgecolor='white')
    axes[1,0].set_title('RFM Score Distribution', fontweight='bold')
    axes[1,0].tick_params(axis='x', rotation=0)

    hv_c = rfm['HighValue'].map({0:'#2E86AB', 1:'#C73E1D'})
    axes[1,1].scatter(rfm['Recency'], rfm['Log_Monetary'],
                      c=hv_c, alpha=0.4, s=15)
    axes[1,1].set_title('Recency vs Monetary by Segment', fontweight='bold')
    axes[1,1].legend(handles=[
        mpatches.Patch(color='#C73E1D', label='High-Value'),
        mpatches.Patch(color='#2E86AB', label='Standard')
    ])

    feat_c = ['Recency','Frequency','Monetary','AvgBasket','UniqueProducts','WeekendRatio']
    sns.heatmap(rfm[feat_c].corr(), ax=axes[1,2], annot=True, fmt='.2f',
                cmap='coolwarm', center=0, square=True,
                cbar_kws={'shrink': 0.8})
    axes[1,2].set_title('Feature Correlation Matrix', fontweight='bold')

    plt.tight_layout()
    p2 = os.path.join(CONFIG['OUTPUT_PATH'], 'fig2_rfm_dashboard.png')
    plt.savefig(p2, dpi=CONFIG['DPI'], bbox_inches='tight')
    plt.close(); print(f"  Saved: {p2}")


# ──────────────────────────────────────────────────────────────────────────────
# 7. MODEL TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'Recency', 'Frequency', 'Log_Monetary', 'Log_AvgBasket',
    'TotalItems', 'UniqueProducts', 'AvgQuantity', 'Log_MaxRevTxn',
    'WeekendRatio', 'PreferredHour', 'AvgMonth', 'RFM_Score'
]


def build_models():
    """Return a dict of instantiated ML models."""
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=CONFIG['RANDOM_STATE'],
            class_weight='balanced', C=1.0
        ),
        'Decision Tree': DecisionTreeClassifier(
            max_depth=8, random_state=CONFIG['RANDOM_STATE'],
            class_weight='balanced', min_samples_split=5
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=150, max_depth=10,
            random_state=CONFIG['RANDOM_STATE'],
            class_weight='balanced', n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.1, max_depth=5,
            random_state=CONFIG['RANDOM_STATE'], subsample=0.8
        ),
        'KNN': KNeighborsClassifier(
            n_neighbors=7, weights='distance', metric='euclidean'
        ),
    }


def train_and_evaluate(rfm: pd.DataFrame):
    """
    Train all models, compute all metrics, run 5-fold CV.
    Returns: (results dict, models dict, X_test, y_test)
    """
    X = rfm[FEATURE_COLS].fillna(0)
    y = rfm['HighValue']

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sc, y,
        test_size=CONFIG['TEST_SIZE'],
        random_state=CONFIG['RANDOM_STATE'],
        stratify=y
    )
    print(f"\n[SPLIT] Train: {len(X_tr)}  Test: {len(X_te)}")

    models  = build_models()
    results = {}

    print("\n[TRAINING]")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        yp    = model.predict(X_te)
        yprob = model.predict_proba(X_te)[:, 1]

        # Hold-out metrics
        acc  = accuracy_score(y_te, yp)
        prec = precision_score(y_te, yp, zero_division=0)
        rec  = recall_score(y_te, yp, zero_division=0)
        f1   = f1_score(y_te, yp, zero_division=0)
        auc  = roc_auc_score(y_te, yprob)
        cm   = confusion_matrix(y_te, yp)

        # Cross-validation
        cv = cross_val_score(model, X_sc, y, cv=CONFIG['CV_FOLDS'],
                             scoring='f1', n_jobs=-1)

        results[name] = {
            'Accuracy':  acc, 'Precision': prec,
            'Recall':    rec, 'F1':        f1,
            'ROC-AUC':   auc, 'CV_mean':   cv.mean(),
            'CV_std':    cv.std(), 'y_prob': yprob,
            'y_pred':    yp, 'cm': cm
        }
        print(f"  {name:<24} Acc={acc:.4f}  F1={f1:.4f}  AUC={auc:.4f}  "
              f"CV-F1={cv.mean():.4f}±{cv.std():.4f}")

    return results, models, X_te, y_te


# ──────────────────────────────────────────────────────────────────────────────
# 8. MODEL COMPARISON VISUALIZATIONS
# ──────────────────────────────────────────────────────────────────────────────
def plot_model_comparison(results: dict, models: dict, y_te, rfm: pd.DataFrame):
    """Generate the 6-panel model comparison dashboard."""
    mnames = list(results.keys())
    shorts = ['LR', 'DT', 'RF', 'GB', 'KNN']
    mlist  = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle('Model Performance Comparison Dashboard',
                 fontsize=18, fontweight='bold')

    # Panel 1: Grouped bar chart
    ax1 = fig.add_subplot(2, 3, 1)
    x = np.arange(len(mlist)); w = 0.15
    for i, (n, sn) in enumerate(zip(mnames, shorts)):
        ax1.bar(x+i*w, [results[n][m] for m in mlist], w,
                label=sn, color=COLORS[i], alpha=0.9)
    ax1.set_title('All Metrics Comparison', fontweight='bold')
    ax1.set_xticks(x+w*2); ax1.set_xticklabels(mlist, rotation=15)
    ax1.set_ylim(0.5, 1.05); ax1.legend(fontsize=8); ax1.set_ylabel('Score')

    # Panel 2: ROC Curves
    ax2 = fig.add_subplot(2, 3, 2)
    for n, c in zip(mnames, COLORS):
        fpr, tpr, _ = roc_curve(y_te, results[n]['y_prob'])
        ax2.plot(fpr, tpr, color=c, lw=2,
                 label=f'{n[:14]} ({results[n]["ROC-AUC"]:.3f})')
    ax2.plot([0,1],[0,1],'k--',lw=1)
    ax2.set_title('ROC Curves', fontweight='bold'); ax2.legend(fontsize=7)
    ax2.set_xlabel('FPR'); ax2.set_ylabel('TPR'); ax2.grid(True, alpha=0.3)

    # Panel 3: CV F1 with error bars
    ax3 = fig.add_subplot(2, 3, 3)
    cvm = [results[n]['CV_mean'] for n in mnames]
    cvs = [results[n]['CV_std']  for n in mnames]
    ax3.bar(shorts, cvm, color=COLORS[:5], alpha=0.85, edgecolor='white')
    ax3.errorbar(range(5), cvm, yerr=cvs, fmt='none', color='black', capsize=5)
    ax3.set_title('5-Fold CV F1 Score ± Std Dev', fontweight='bold')
    ax3.set_ylim(0.5, 1.05)
    for i,(m,s) in enumerate(zip(cvm,cvs)):
        ax3.text(i, m+s+0.01, f'{m:.3f}', ha='center', fontsize=9, fontweight='bold')

    # Panel 4: Confusion matrix of best model
    best = max(results, key=lambda n: results[n]['ROC-AUC'])
    ax4  = fig.add_subplot(2, 3, 4)
    ConfusionMatrixDisplay(
        results[best]['cm'], display_labels=['Standard','High-Value']
    ).plot(ax=ax4, cmap='Blues', colorbar=False)
    ax4.set_title(f'Confusion Matrix — {best}', fontweight='bold')

    # Panel 5: Feature importance (Random Forest)
    ax5 = fig.add_subplot(2, 3, 5)
    fi  = pd.Series(models['Random Forest'].feature_importances_,
                    index=FEATURE_COLS).sort_values(ascending=True)
    fi.plot(kind='barh', ax=ax5, color='#2E86AB', edgecolor='white')
    ax5.set_title('Feature Importance — Random Forest', fontweight='bold')
    ax5.set_xlabel('Gini Importance')

    # Panel 6: Radar chart
    ax6   = fig.add_subplot(2, 3, 6, polar=True)
    angs  = np.linspace(0, 2*np.pi, len(mlist), endpoint=False).tolist() + [0]
    for n, c in zip(mnames, COLORS):
        v = [results[n][m] for m in mlist] + [results[n][mlist[0]]]
        ax6.plot(angs, v, 'o-', lw=2, color=c, label=n[:8])
        ax6.fill(angs, v, alpha=0.07, color=c)
    ax6.set_xticks(angs[:-1]); ax6.set_xticklabels(mlist, size=9)
    ax6.set_ylim(0.5, 1.0)
    ax6.set_title('Model Profile Radar Chart', fontweight='bold', pad=20)
    ax6.legend(loc='upper right', bbox_to_anchor=(1.5, 1.1), fontsize=7)

    plt.tight_layout()
    p3 = os.path.join(CONFIG['OUTPUT_PATH'], 'fig3_model_comparison.png')
    plt.savefig(p3, dpi=CONFIG['DPI'], bbox_inches='tight')
    plt.close(); print(f"  Saved: {p3}")


# ──────────────────────────────────────────────────────────────────────────────
# 9. RESULTS SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
def print_results_table(results: dict):
    """Print a formatted results table and save to CSV."""
    print("\n" + "="*75)
    print("  FINAL MODEL PERFORMANCE SUMMARY")
    print(f"  {'Model':<25}{'Accuracy':>9}{'Precision':>10}{'Recall':>8}{'F1':>8}{'ROC-AUC':>10}")
    print("="*75)
    for n, r in results.items():
        print(f"  {n:<25}{r['Accuracy']:>9.4f}{r['Precision']:>10.4f}"
              f"{r['Recall']:>8.4f}{r['F1']:>8.4f}{r['ROC-AUC']:>10.4f}")
    best = max(results, key=lambda n: results[n]['ROC-AUC'])
    print("="*75)
    print(f"  🏆 Best Model (ROC-AUC): {best}")

    # Save CSV
    res_df = pd.DataFrame(
        {n: {k:v for k,v in r.items() if k not in ['y_prob','y_pred','cm']}
         for n, r in results.items()}
    ).T
    path = os.path.join(CONFIG['OUTPUT_PATH'], 'model_results.csv')
    res_df.to_csv(path)
    print(f"\n  Results saved → {path}")


# ──────────────────────────────────────────────────────────────────────────────
# 10. MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  RETAIL CUSTOMER INTELLIGENCE ENGINE — ML PIPELINE")
    print("  2026 Industry-Level Implementation")
    print("=" * 65)

    # Pipeline
    df       = load_data(CONFIG['DATA_PATH'])
    _        = data_quality_report(df)
    df_clean = preprocess(df)
    rfm      = engineer_features(df_clean)

    print("\n[EDA] Generating visualizations...")
    eda_visualizations(df_clean, rfm)

    results, models, X_te, y_te = train_and_evaluate(rfm)
    plot_model_comparison(results, models, y_te, rfm)
    print_results_table(results)

    # Save RFM feature table
    rfm_path = os.path.join(CONFIG['OUTPUT_PATH'], 'rfm_features.csv')
    rfm.to_csv(rfm_path, index=False)
    print(f"\n[EXPORT] RFM features saved → {rfm_path}")
    print("\n✅ Pipeline complete. All outputs in /outputs/")


if __name__ == "__main__":
    main()
