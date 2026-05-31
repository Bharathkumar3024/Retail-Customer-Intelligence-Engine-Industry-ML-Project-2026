"""
================================================================================
  RETAIL CUSTOMER INTELLIGENCE ENGINE — Streamlit Dashboard
  Run:  streamlit run app/streamlit_app.py
================================================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              roc_curve, ConfusionMatrixDisplay)

# ──────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Customer Intelligence Engine",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#44BBA4']

# ──────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 800; color: #2E86AB;
        text-align: center; padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem; border-radius: 12px; color: white;
        text-align: center; margin: 0.5rem 0;
    }
    .section-title {
        font-size: 1.4rem; font-weight: 700; color: #2E86AB;
        border-left: 4px solid #2E86AB; padding-left: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }
    .insight-box {
        background: #f0f7ff; border: 1px solid #2E86AB;
        border-radius: 8px; padding: 1rem; margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/machine-learning.png", width=80)
    st.title("⚙️ Control Panel")
    st.markdown("---")

    uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"])

    st.markdown("### Model Settings")
    test_size     = st.slider("Test Split Size", 0.10, 0.40, 0.20, 0.05)
    high_val_pct  = st.slider("High-Value Threshold (%)", 50, 90, 70, 5)
    cv_folds      = st.slider("CV Folds", 3, 10, 5, 1)

    st.markdown("### Select Models")
    use_lr  = st.checkbox("Logistic Regression",  True)
    use_dt  = st.checkbox("Decision Tree",         True)
    use_rf  = st.checkbox("Random Forest",         True)
    use_gb  = st.checkbox("Gradient Boosting",     True)
    use_knn = st.checkbox("KNN",                   True)

    run_button = st.button("🚀 Run ML Pipeline", use_container_width=True)
    st.markdown("---")
    st.markdown("**Retail Customer Intelligence Engine**\nIndustry ML Project 2026")


# ──────────────────────────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="main-title">🛒 Retail Customer Intelligence Engine</div>',
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center; color:#666; font-size:1.05rem;'>"
    "Industry-Level Machine Learning Platform | RFM Analytics | Multi-Model Comparison</p>",
    unsafe_allow_html=True
)
st.markdown("---")


# ──────────────────────────────────────────────────────────────────────────────
# DATA PIPELINE FUNCTIONS
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process(file_path_or_buf, hv_pct):
    df = pd.read_csv(file_path_or_buf, encoding='unicode_escape')
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True, errors='coerce')

    df_c = df[
        (df['Quantity'] > 0) & (df['UnitPrice'] > 0) &
        df['CustomerID'].notna() &
        (~df['InvoiceNo'].astype(str).str.startswith('C'))
    ].copy()

    df_c['Revenue']   = df_c['Quantity'] * df_c['UnitPrice']
    df_c['Hour']      = df_c['InvoiceDate'].dt.hour
    df_c['DayOfWeek'] = df_c['InvoiceDate'].dt.dayofweek
    df_c['Month']     = df_c['InvoiceDate'].dt.month
    df_c['IsWeekend'] = (df_c['DayOfWeek'] >= 5).astype(int)

    snap = df_c['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm  = df_c.groupby('CustomerID').agg(
        Recency         = ('InvoiceDate', lambda x: (snap - x.max()).days),
        Frequency       = ('InvoiceNo',   'nunique'),
        Monetary        = ('Revenue',     'sum'),
        AvgBasket       = ('Revenue',     'mean'),
        TotalItems      = ('Quantity',    'sum'),
        UniqueProducts  = ('StockCode',   'nunique'),
        AvgQuantity     = ('Quantity',    'mean'),
        MaxRevTxn       = ('Revenue',     'max'),
        WeekendRatio    = ('IsWeekend',   'mean'),
        PreferredHour   = ('Hour',        lambda x: x.mode()[0]),
        AvgMonth        = ('Month',       'mean'),
    ).reset_index()

    for col in ['Monetary', 'AvgBasket', 'MaxRevTxn', 'TotalItems']:
        rfm[f'Log_{col}'] = np.log1p(rfm[col])

    rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'),   q=5, labels=[5,4,3,2,1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1,2,3,4,5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'),  q=5, labels=[1,2,3,4,5])
    rfm['RFM_Score'] = rfm['R_Score'].astype(int)+rfm['F_Score'].astype(int)+rfm['M_Score'].astype(int)

    threshold       = rfm['Monetary'].quantile(hv_pct/100)
    rfm['HighValue'] = (rfm['Monetary'] >= threshold).astype(int)

    return df, df_c, rfm


def train_models(rfm, test_size, cv_folds, selected_models):
    fcols = ['Recency','Frequency','Log_Monetary','Log_AvgBasket',
             'TotalItems','UniqueProducts','AvgQuantity','Log_MaxRevTxn',
             'WeekendRatio','PreferredHour','AvgMonth','RFM_Score']
    X = rfm[fcols].fillna(0)
    y = rfm['HighValue']
    X_sc = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=test_size,
                                               random_state=42, stratify=y)

    all_models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Decision Tree':       DecisionTreeClassifier(max_depth=8, random_state=42, class_weight='balanced'),
        'Random Forest':       RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced'),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
        'KNN':                 KNeighborsClassifier(n_neighbors=7, weights='distance'),
    }
    models = {k:v for k,v in all_models.items() if k in selected_models}

    results = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        yp    = model.predict(X_te)
        yprob = model.predict_proba(X_te)[:,1]
        cv    = cross_val_score(model, X_sc, y, cv=cv_folds, scoring='f1')
        results[name] = {
            'Accuracy':  accuracy_score(y_te, yp),
            'Precision': precision_score(y_te, yp, zero_division=0),
            'Recall':    recall_score(y_te, yp, zero_division=0),
            'F1':        f1_score(y_te, yp, zero_division=0),
            'ROC-AUC':   roc_auc_score(y_te, yprob),
            'CV_mean':   cv.mean(), 'CV_std': cv.std(),
            'y_prob':    yprob, 'y_pred': yp,
            'cm':        confusion_matrix(y_te, yp), 'model': model
        }
    return results, models, X_te, y_te, fcols


# ──────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD TABS
# ──────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dataset Overview",
    "🔬 EDA",
    "🤖 Model Training",
    "📈 Model Comparison",
    "🎯 Predict Customer"
])

# Determine data source
data_source = uploaded_file if uploaded_file else "data/customer_retail.csv"

try:
    df, df_c, rfm = load_and_process(data_source, high_val_pct)
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"Could not load data: {e}. Please upload the dataset CSV.")

if data_loaded:
    # ── TAB 1: DATASET OVERVIEW ───────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-title">📋 Dataset Overview</div>',
                    unsafe_allow_html=True)

        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Total Transactions", f"{len(df):,}")
        col2.metric("Unique Customers",   f"{df['CustomerID'].nunique():,}")
        col3.metric("Unique Invoices",    f"{df['InvoiceNo'].nunique():,}")
        col4.metric("Countries",          f"{df['Country'].nunique()}")
        col5.metric("Products",           f"{df['StockCode'].nunique():,}")

        st.markdown('<div class="section-title">🔍 Data Quality Report</div>',
                    unsafe_allow_html=True)
        quality_data = {
            "Issue": ["Missing CustomerID","Missing Description","Negative Quantity (Returns)",
                      "Zero/Negative UnitPrice","Cancellation Invoices"],
            "Count": [
                df['CustomerID'].isna().sum(),
                df['Description'].isna().sum(),
                (df['Quantity']<0).sum(),
                (df['UnitPrice']<=0).sum(),
                df['InvoiceNo'].astype(str).str.startswith('C').sum()
            ]
        }
        q_df = pd.DataFrame(quality_data)
        q_df['% of Total'] = (q_df['Count'] / len(df) * 100).round(2)
        st.dataframe(q_df, use_container_width=True)

        st.markdown('<div class="section-title">📄 Sample Data</div>', unsafe_allow_html=True)
        st.dataframe(df.head(20), use_container_width=True)

        st.markdown('<div class="section-title">📊 RFM Feature Table (Top 20)</div>',
                    unsafe_allow_html=True)
        display_cols = ['CustomerID','Recency','Frequency','Monetary','HighValue','RFM_Score']
        st.dataframe(rfm[display_cols].sort_values('Monetary',ascending=False).head(20),
                     use_container_width=True)

    # ── TAB 2: EDA ────────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-title">📊 Exploratory Data Analysis</div>',
                    unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(8, 5))
            tc = df_c.groupby('Country')['Revenue'].sum().nlargest(10)
            ax.barh(tc.index[::-1], tc.values[::-1]/1e3, color='#2E86AB')
            ax.set_title('Top 10 Countries by Revenue', fontweight='bold')
            ax.set_xlabel('Revenue (£K)')
            plt.tight_layout(); st.pyplot(fig); plt.close()

        with col2:
            fig, ax = plt.subplots(figsize=(8, 5))
            monthly = df_c.groupby(df_c['InvoiceDate'].dt.to_period('M'))['Revenue'].sum()
            idx = list(range(len(monthly)))
            ax.plot(idx, monthly.values/1e3, marker='o', color='#A23B72', lw=2.5)
            ax.fill_between(idx, monthly.values/1e3, alpha=0.15, color='#A23B72')
            ax.set_title('Monthly Revenue Trend', fontweight='bold')
            ax.set_ylabel('Revenue (£K)')
            plt.tight_layout(); st.pyplot(fig); plt.close()

        col3, col4 = st.columns(2)
        with col3:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(rfm['Recency'], bins=40, color='#F18F01', edgecolor='white', alpha=0.85)
            ax.axvline(rfm['Recency'].median(), color='red', ls='--', lw=2, label='Median')
            ax.set_title('Recency Distribution', fontweight='bold'); ax.legend()
            plt.tight_layout(); st.pyplot(fig); plt.close()

        with col4:
            fig, ax = plt.subplots(figsize=(8, 5))
            hv_c = rfm['HighValue'].map({0:'#2E86AB', 1:'#C73E1D'})
            ax.scatter(rfm['Recency'], rfm['Log_Monetary'], c=hv_c, alpha=0.4, s=15)
            ax.set_title('Recency vs Monetary by Segment', fontweight='bold')
            ax.legend(handles=[mpatches.Patch(color='#C73E1D',label='High-Value'),
                                mpatches.Patch(color='#2E86AB',label='Standard')])
            plt.tight_layout(); st.pyplot(fig); plt.close()

        st.markdown("#### Feature Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10, 7))
        feat_c = ['Recency','Frequency','Monetary','AvgBasket','UniqueProducts','WeekendRatio']
        sns.heatmap(rfm[feat_c].corr(), ax=ax, annot=True, fmt='.2f',
                    cmap='coolwarm', center=0, square=True)
        ax.set_title('Feature Correlation Matrix', fontweight='bold')
        plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── TAB 3: MODEL TRAINING ─────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title">🤖 Model Training</div>',
                    unsafe_allow_html=True)
        selected = []
        if use_lr:  selected.append('Logistic Regression')
        if use_dt:  selected.append('Decision Tree')
        if use_rf:  selected.append('Random Forest')
        if use_gb:  selected.append('Gradient Boosting')
        if use_knn: selected.append('KNN')

        if not selected:
            st.warning("Please select at least one model from the sidebar.")
        elif run_button or True:
            with st.spinner("Training models..."):
                results, models, X_te, y_te, fcols = train_models(
                    rfm, test_size, cv_folds, selected
                )
            st.success("✅ All models trained successfully!")

            metrics_df = pd.DataFrame({
                n: {k:v for k,v in r.items() if k in ['Accuracy','Precision','Recall','F1','ROC-AUC','CV_mean']}
                for n, r in results.items()
            }).T.round(4)
            metrics_df.columns = ['Accuracy','Precision','Recall','F1','ROC-AUC','CV-F1']
            st.markdown("#### Results Table")
            st.dataframe(metrics_df.style.highlight_max(axis=0, color='#d4edda')
                                          .highlight_min(axis=0, color='#f8d7da'),
                         use_container_width=True)

            best = max(results, key=lambda n: results[n]['ROC-AUC'])
            st.markdown(f"<div class='insight-box'>🏆 <b>Best Model:</b> {best} "
                        f"(ROC-AUC = {results[best]['ROC-AUC']:.4f})</div>",
                        unsafe_allow_html=True)

            st.session_state['results'] = results
            st.session_state['models']  = models
            st.session_state['y_te']    = y_te
            st.session_state['fcols']   = fcols

    # ── TAB 4: MODEL COMPARISON ───────────────────────────────────────────
    with tab4:
        st.markdown('<div class="section-title">📈 Visual Model Comparison</div>',
                    unsafe_allow_html=True)

        if 'results' not in st.session_state:
            st.info("Run the ML pipeline in the Model Training tab first.")
        else:
            results = st.session_state['results']
            models  = st.session_state['models']
            y_te    = st.session_state['y_te']
            fcols   = st.session_state['fcols']
            mnames  = list(results.keys())
            shorts  = [n[:3].upper() for n in mnames]
            mlist   = ['Accuracy','Precision','Recall','F1','ROC-AUC']

            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots(figsize=(8, 5))
                for n, c in zip(mnames, COLORS):
                    fpr, tpr, _ = roc_curve(y_te, results[n]['y_prob'])
                    ax.plot(fpr, tpr, color=c, lw=2,
                            label=f'{n[:14]} ({results[n]["ROC-AUC"]:.3f})')
                ax.plot([0,1],[0,1],'k--')
                ax.set_title('ROC Curves', fontweight='bold')
                ax.legend(fontsize=8); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
                plt.tight_layout(); st.pyplot(fig); plt.close()

            with col2:
                fig, ax = plt.subplots(figsize=(8, 5))
                cvm = [results[n]['CV_mean'] for n in mnames]
                cvs = [results[n]['CV_std']  for n in mnames]
                ax.bar(shorts, cvm, color=COLORS[:len(mnames)], alpha=0.85, edgecolor='white')
                ax.errorbar(range(len(mnames)), cvm, yerr=cvs, fmt='none', color='black', capsize=5)
                ax.set_title('CV F1 Score ± Std', fontweight='bold')
                ax.set_ylim(0.5, 1.05)
                plt.tight_layout(); st.pyplot(fig); plt.close()

            if 'Random Forest' in models:
                st.markdown("#### Feature Importance — Random Forest")
                fig, ax = plt.subplots(figsize=(10, 5))
                fi = pd.Series(models['Random Forest'].feature_importances_,
                               index=fcols).sort_values(ascending=True)
                fi.plot(kind='barh', ax=ax, color='#2E86AB', edgecolor='white')
                ax.set_title('Feature Importance (Gini)', fontweight='bold')
                plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── TAB 5: PREDICT ────────────────────────────────────────────────────
    with tab5:
        st.markdown('<div class="section-title">🎯 Predict Customer Value</div>',
                    unsafe_allow_html=True)
        st.markdown("Enter customer RFM metrics to predict if they are **High-Value**.")

        col1, col2, col3 = st.columns(3)
        with col1:
            recency  = st.number_input("Recency (days)", 1, 400, 30)
            freq     = st.number_input("Frequency (invoices)", 1, 200, 5)
            monetary = st.number_input("Monetary (£)", 10.0, 100000.0, 500.0)
        with col2:
            avg_basket   = st.number_input("Avg Basket (£)", 5.0, 5000.0, 100.0)
            total_items  = st.number_input("Total Items", 1, 10000, 50)
            unique_prod  = st.number_input("Unique Products", 1, 500, 20)
        with col3:
            avg_qty      = st.number_input("Avg Quantity", 1.0, 100.0, 5.0)
            max_rev      = st.number_input("Max Single Transaction (£)", 5.0, 50000.0, 200.0)
            weekend_r    = st.slider("Weekend Ratio", 0.0, 1.0, 0.2)
            pref_hour    = st.selectbox("Preferred Hour", list(range(0,24)), index=10)

        rfm_score = st.slider("RFM Score (3–15)", 3, 15, 9)

        if st.button("🔮 Predict", use_container_width=True):
            if 'models' not in st.session_state:
                st.error("Please run the ML pipeline first.")
            else:
                input_data = np.array([[
                    recency, freq, np.log1p(monetary), np.log1p(avg_basket),
                    total_items, unique_prod, avg_qty, np.log1p(max_rev),
                    weekend_r, pref_hour, 6.0, rfm_score
                ]])
                scaler   = StandardScaler()
                rfm_feat = rfm[['Recency','Frequency','Log_Monetary','Log_AvgBasket',
                                 'TotalItems','UniqueProducts','AvgQuantity','Log_MaxRevTxn',
                                 'WeekendRatio','PreferredHour','AvgMonth','RFM_Score']].fillna(0)
                scaler.fit(rfm_feat)
                input_sc = scaler.transform(input_data)

                best_model = max(st.session_state['results'],
                                 key=lambda n: st.session_state['results'][n]['ROC-AUC'])
                model = st.session_state['models'][best_model]
                pred  = model.predict(input_sc)[0]
                prob  = model.predict_proba(input_sc)[0][1]

                if pred == 1:
                    st.success(f"✅ **HIGH-VALUE CUSTOMER** — Confidence: {prob*100:.1f}%")
                    st.markdown(f"<div class='insight-box'>💡 This customer is in the <b>top 30%</b> "
                                f"by spending. Recommend: Loyalty rewards, early access to sales, "
                                f"premium support.</div>", unsafe_allow_html=True)
                else:
                    st.warning(f"📋 **STANDARD CUSTOMER** — High-Value Probability: {prob*100:.1f}%")
                    st.markdown(f"<div class='insight-box'>💡 Recommend: Win-back campaigns, "
                                f"bundle offers, personalised recommendations to increase basket size.</div>",
                                unsafe_allow_html=True)

else:
    st.info("👈 Please upload the customer retail CSV from the sidebar to begin.")
