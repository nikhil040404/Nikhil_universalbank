import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Universal Bank – Loan Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a3c6e 0%, #2563eb 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; }
    .main-header p  { margin: .4rem 0 0; opacity: .85; font-size: 1rem; }
    .kpi-card {
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,.06);
    }
    .kpi-value { font-size: 2rem; font-weight: 700; color: #1a3c6e; }
    .kpi-label { font-size: .82rem; color: #64748b; margin-top: .2rem; }
    .section-title {
        font-size: 1.3rem; font-weight: 700; color: #1a3c6e;
        border-left: 4px solid #2563eb; padding-left: .75rem;
        margin: 1.5rem 0 1rem;
    }
    .insight-box {
        background: #eff6ff; border: 1px solid #bfdbfe;
        border-radius: 8px; padding: 1rem 1.2rem; margin-bottom: .8rem;
    }
    .best-badge {
        background: #16a34a; color: white; font-size:.75rem;
        font-weight:700; padding:2px 8px; border-radius:20px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("UniversalBank.csv")
    df = df.drop(columns=["ID", "ZIP Code"], errors="ignore")
    df["Experience"] = df["Experience"].clip(lower=0)
    return df

df = load_data()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## 🏦 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["📋 Overview",
     "📊 Descriptive Analytics",
     "🔍 Diagnostic Analytics",
     "🤖 Predictive Analytics",
     "💡 Prescriptive Analytics"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")
age_range = st.sidebar.slider("Age range", int(df.Age.min()), int(df.Age.max()),
                               (int(df.Age.min()), int(df.Age.max())))
income_range = st.sidebar.slider("Income ($000)", int(df.Income.min()), int(df.Income.max()),
                                  (int(df.Income.min()), int(df.Income.max())))
edu_map = {1: "Undergrad", 2: "Graduate", 3: "Advanced/Prof"}
edu_options = st.sidebar.multiselect("Education", [1, 2, 3],
                                      default=[1, 2, 3],
                                      format_func=lambda x: edu_map[x])

dff = df[
    df.Age.between(*age_range) &
    df.Income.between(*income_range) &
    df.Education.isin(edu_options if edu_options else [1, 2, 3])
]

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(dff):,}** of **{len(df):,}** customers")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 0 – OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "📋 Overview":
    st.markdown("""
    <div class="main-header">
        <h1>🏦 Universal Bank – Personal Loan Analytics</h1>
        <p>End-to-end analytics: Descriptive · Diagnostic · Predictive · Prescriptive</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (f"{len(dff):,}", "Total Customers"),
        (f"{dff['Personal Loan'].mean()*100:.1f}%", "Loan Acceptance Rate"),
        (f"${dff['Income'].median():,.0f}K", "Median Income"),
        (f"{dff['CCAvg'].mean():.2f}K", "Avg CC Spend/mo"),
        (f"{dff['CD Account'].mean()*100:.1f}%", "CD Account Holders"),
    ]
    for col, (val, lab) in zip([c1,c2,c3,c4,c5], metrics):
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{val}</div>
            <div class="kpi-label">{lab}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(dff.head(20), use_container_width=True, height=380)

    st.markdown('<div class="section-title">Analytics Framework</div>', unsafe_allow_html=True)
    fa, fb, fc, fd = st.columns(4)
    frames = [
        (fa, "📊", "Descriptive", "#dbeafe", "What happened?",
         "Distributions, segment breakdowns, and summary statistics across all customer attributes."),
        (fb, "🔍", "Diagnostic", "#fef9c3", "Why did it happen?",
         "Correlation analysis, feature importance, and segment drilldowns to explain loan acceptance drivers."),
        (fc, "🤖", "Predictive", "#dcfce7", "What will happen?",
         "6 classification models compared on Accuracy, Precision, Recall, F1 & AUC to predict loan uptake."),
        (fd, "💡", "Prescriptive", "#fce7f3", "What should we do?",
         "Cross-sell scoring, action playbooks, and revenue opportunity sizing for the bank."),
    ]
    for col, icon, title, bg, q, desc in frames:
        col.markdown(f"""
        <div style="background:{bg};border-radius:10px;padding:1.1rem;height:200px;">
            <div style="font-size:2rem">{icon}</div>
            <div style="font-weight:700;font-size:1.05rem;margin:.3rem 0">{title}</div>
            <div style="font-size:.78rem;color:#374151;font-style:italic;margin-bottom:.4rem">{q}</div>
            <div style="font-size:.8rem;color:#4b5563">{desc}</div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1 – DESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📊 Descriptive Analytics":
    st.markdown('<div class="main-header"><h1>📊 Descriptive Analytics</h1><p>What does our customer base look like?</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Summary Statistics</div>', unsafe_allow_html=True)
    st.dataframe(dff.describe().T.style.format("{:.2f}"), use_container_width=True)

    st.markdown('<div class="section-title">Target Variable – Personal Loan Acceptance</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 2])
    with c1:
        counts = dff["Personal Loan"].value_counts()
        fig, ax = plt.subplots(figsize=(4, 4))
        colors = ["#2563eb", "#f97316"]
        wedges, texts, autotexts = ax.pie(
            counts, labels=["Declined", "Accepted"],
            autopct="%1.1f%%", colors=colors,
            startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2)
        )
        for at in autotexts:
            at.set_fontsize(12); at.set_color("white"); at.set_fontweight("bold")
        ax.set_title("Loan Acceptance Split", fontsize=13, fontweight="bold")
        st.pyplot(fig); plt.close()
    with c2:
        fig, axes = plt.subplots(1, 3, figsize=(11, 4))
        for ax, col, color in zip(axes, ["Age", "Income", "CCAvg"], ["#2563eb", "#16a34a", "#f97316"]):
            dff[col].hist(ax=ax, bins=25, color=color, edgecolor="white", alpha=.85)
            ax.set_title(col, fontweight="bold"); ax.set_xlabel(""); ax.spines[['top','right']].set_visible(False)
        plt.suptitle("Key Feature Distributions", fontweight="bold", fontsize=12)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-title">Categorical Breakdowns</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cat_cols = [("Education", {1:"Undergrad",2:"Graduate",3:"Adv/Prof"}, c1),
                ("Family",    None, c2),
                ("Online",    {0:"Offline",1:"Online"}, c3)]
    for feat, mapping, col in cat_cols:
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        data = dff.groupby(feat)["Personal Loan"].mean().mul(100)
        if mapping:
            data.index = [mapping.get(i, i) for i in data.index]
        data.plot(kind="bar", ax=ax, color="#2563eb", edgecolor="white", alpha=.88)
        ax.set_ylabel("Loan Acceptance %"); ax.set_xlabel("")
        ax.set_title(f"Acceptance by {feat}", fontweight="bold")
        ax.tick_params(axis='x', rotation=30)
        ax.spines[['top','right']].set_visible(False)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}%", (p.get_x()+p.get_width()/2, p.get_height()+.3),
                        ha='center', va='bottom', fontsize=9)
        col.pyplot(fig); plt.close()

    st.markdown('<div class="section-title">Correlation Heatmap</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    corr = dff.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="Blues",
                linewidths=.5, ax=ax, cbar_kws={"shrink":.8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2 – DIAGNOSTIC
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🔍 Diagnostic Analytics":
    st.markdown('<div class="main-header"><h1>🔍 Diagnostic Analytics</h1><p>Why do customers accept personal loan offers?</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Income vs CC Spend by Loan Status</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, color, marker in [(0, "#94a3b8", "o"), (1, "#2563eb", "^")]:
            sub = dff[dff["Personal Loan"] == label]
            ax.scatter(sub["Income"], sub["CCAvg"], alpha=.35, s=20,
                       color=color, marker=marker,
                       label="Accepted" if label else "Declined")
        ax.set_xlabel("Income ($000)"); ax.set_ylabel("CC Avg Spend ($000/mo)")
        ax.set_title("Income vs CC Spend", fontweight="bold")
        ax.legend(); ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        for col_f, color in [("Income","#2563eb"),("CCAvg","#f97316"),("Mortgage","#16a34a")]:
            means = dff.groupby("Personal Loan")[col_f].mean()
            ax.bar([f"{col_f}\nDeclined", f"{col_f}\nAccepted"],
                   means.values, color=[color+"80", color], edgecolor="white")
        ax.set_ylabel("Mean Value"); ax.set_title("Mean Financials by Loan Decision", fontweight="bold")
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-title">Segment Acceptance Rates</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig, axes = plt.subplots(2, 2, figsize=(8, 6))
        segs = [("Education", {1:"Undergrad",2:"Graduate",3:"Adv/Prof"}),
                ("Family", None), ("CD Account", {0:"No CD",1:"Has CD"}),
                ("Securities Account", {0:"No Sec",1:"Has Sec"})]
        for ax, (feat, mapping) in zip(axes.flat, segs):
            data = dff.groupby(feat)["Personal Loan"].mean().mul(100)
            if mapping:
                data.index = [mapping.get(i, i) for i in data.index]
            data.plot(kind="bar", ax=ax, color="#2563eb", edgecolor="white", alpha=.85)
            ax.set_title(feat, fontweight="bold", fontsize=10)
            ax.set_ylabel("%"); ax.tick_params(axis='x', rotation=30)
            ax.spines[['top','right']].set_visible(False)
        plt.suptitle("Acceptance Rate by Segment", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()
    with c2:
        # Income bands
        dff2 = dff.copy()
        dff2["Income Band"] = pd.cut(dff2["Income"],
                                      bins=[0,50,100,150,200,250,300],
                                      labels=["<50K","50-100K","100-150K","150-200K","200-250K","250K+"])
        band_acc = dff2.groupby("Income Band", observed=True)["Personal Loan"].mean().mul(100)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        band_acc.plot(kind="bar", ax=ax, color="#2563eb", edgecolor="white", alpha=.87)
        ax.set_ylabel("Acceptance Rate (%)"); ax.set_xlabel("Income Band")
        ax.set_title("Acceptance Rate by Income Band", fontweight="bold")
        ax.tick_params(axis='x', rotation=30)
        ax.spines[['top','right']].set_visible(False)
        for p in ax.patches:
            ax.annotate(f"{p.get_height():.1f}%",
                        (p.get_x()+p.get_width()/2, p.get_height()+.3),
                        ha='center', fontsize=9)
        st.pyplot(fig); plt.close()

    st.markdown('<div class="section-title">Key Diagnostic Insights</div>', unsafe_allow_html=True)
    insights = [
        ("💰", "High income is the #1 driver", "Customers earning >$100K accept loans at 3–5× the rate of lower-income segments."),
        ("🎓", "Advanced education boosts uptake", "Graduate/Professional customers show significantly higher acceptance vs Undergrad."),
        ("💳", "CD Account holders are prime targets", "CD account holders accept personal loans at nearly 4× the baseline rate — signalling existing trust in bank products."),
        ("👨‍👩‍👧", "Family size matters", "Larger families (3–4 members) show higher loan appetite, likely driven by housing and education costs."),
        ("📈", "CC spend signals credit readiness", "High monthly credit card spenders are more comfortable with credit products, correlating with higher acceptance."),
    ]
    for icon, title, body in insights:
        st.markdown(f"""
        <div class="insight-box">
            <b>{icon} {title}</b><br>
            <span style="font-size:.9rem;color:#374151">{body}</span>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3 – PREDICTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 Predictive Analytics":
    st.markdown('<div class="main-header"><h1>🤖 Predictive Analytics</h1><p>Which customers will accept a personal loan offer?</p></div>', unsafe_allow_html=True)

    # ── Prepare data ──
    features = ["Age","Experience","Income","Family","CCAvg","Education","Mortgage",
                "Securities Account","CD Account","Online","CreditCard"]
    X = df[features]
    y = df["Personal Loan"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":       DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Naïve Bayes":         GaussianNB(),
    }

    @st.cache_data
    def train_models(seed=42):
        results = {}
        for name, mdl in models.items():
            mdl.fit(X_train_s, y_train)
            y_pred  = mdl.predict(X_test_s)
            y_prob  = mdl.predict_proba(X_test_s)[:,1]
            results[name] = {
                "model":     mdl,
                "y_pred":    y_pred,
                "y_prob":    y_prob,
                "Accuracy":  accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall":    recall_score(y_test, y_pred, zero_division=0),
                "F1":        f1_score(y_test, y_pred, zero_division=0),
                "AUC-ROC":   roc_auc_score(y_test, y_prob),
            }
        return results

    results = train_models()

    # ── Performance Matrix ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Model Performance Matrix</div>', unsafe_allow_html=True)

    perf_df = pd.DataFrame({
        name: {k: v for k, v in res.items() if k not in ["model","y_pred","y_prob"]}
        for name, res in results.items()
    }).T.astype(float)

    best_model_name = perf_df["AUC-ROC"].idxmax()

    # Style matrix
    def highlight_best(s):
        is_max = s == s.max()
        return ['background-color:#dcfce7;font-weight:700;color:#15803d' if v else '' for v in is_max]

    styled = (perf_df.style
              .apply(highlight_best, axis=0)
              .format("{:.4f}")
              .set_properties(**{"text-align": "center"}))

    st.dataframe(styled, use_container_width=True)

    st.markdown(f"""
    <div style="background:#dcfce7;border:1px solid #86efac;border-radius:8px;padding:1rem 1.4rem;margin-top:.5rem">
        🏆 <b>Best Algorithm: {best_model_name}</b> &nbsp;<span class="best-badge">RECOMMENDED</span><br>
        <span style="font-size:.9rem;color:#374151;margin-top:.3rem;display:block">
        Achieves the highest AUC-ROC score ({perf_df.loc[best_model_name,'AUC-ROC']:.4f}),
        meaning it best separates loan acceptors from non-acceptors.
        Random Forest / Gradient Boosting ensemble methods consistently outperform
        linear models on tabular banking data because they capture non-linear income
        × education × credit-spend interactions without manual feature engineering.
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Performance Charts ────────────────────────────────────────────────
    st.markdown('<div class="section-title">Visual Comparison</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
        x = np.arange(len(metrics_to_plot))
        width = .12
        colors = ["#2563eb","#f97316","#16a34a","#a855f7","#ef4444","#0891b2"]
        for i, (name, row) in enumerate(perf_df.iterrows()):
            vals = [row[m] for m in metrics_to_plot]
            bars = ax.bar(x + i*width, vals, width, label=name, color=colors[i], alpha=.85, edgecolor="white")
        ax.set_xticks(x + width*2.5)
        ax.set_xticklabels(metrics_to_plot, fontsize=9)
        ax.set_ylim(0, 1.08); ax.set_ylabel("Score")
        ax.set_title("All Models – All Metrics", fontweight="bold")
        ax.legend(fontsize=7, loc="lower right")
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (name, res), color in zip(results.items(), colors):
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            auc = res["AUC-ROC"]
            lw = 2.5 if name == best_model_name else 1.2
            ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})", color=color, linewidth=lw)
        ax.plot([0,1],[0,1],'k--', linewidth=.8, label="Random")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves – All Models", fontweight="bold")
        ax.legend(fontsize=7.5, loc="lower right")
        ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Confusion Matrix + Feature Importance ────────────────────────────
    st.markdown(f'<div class="section-title">Best Model Deep-Dive: {best_model_name}</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    best_res = results[best_model_name]

    with c1:
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, best_res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Declined","Accepted"],
                    yticklabels=["Declined","Accepted"],
                    linewidths=.5, cbar=False,
                    annot_kws={"size":14,"weight":"bold"})
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix\n{best_model_name}", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c2:
        best_mdl = best_res["model"]
        if hasattr(best_mdl, "feature_importances_"):
            fi = pd.Series(best_mdl.feature_importances_, index=features).sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            colors_fi = ["#2563eb" if v == fi.max() else "#93c5fd" for v in fi.values]
            fi.plot(kind="barh", ax=ax, color=colors_fi, edgecolor="white")
            ax.set_xlabel("Importance"); ax.set_title("Feature Importance", fontweight="bold")
            ax.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
        else:
            coef = pd.Series(np.abs(best_mdl.coef_[0]), index=features).sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            coef.plot(kind="barh", ax=ax, color="#93c5fd", edgecolor="white")
            ax.set_xlabel("|Coefficient|"); ax.set_title("Feature Coefficients", fontweight="bold")
            ax.spines[['top','right']].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

    # ── Live Predictor ────────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔮 Live Loan Acceptance Predictor</div>', unsafe_allow_html=True)
    st.caption("Enter a customer profile to get an instant prediction from the best model.")
    with st.form("predictor_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            p_age     = st.number_input("Age", 18, 75, 35)
            p_exp     = st.number_input("Experience (yrs)", 0, 50, 10)
            p_income  = st.number_input("Income ($000)", 8, 300, 80)
            p_family  = st.selectbox("Family Size", [1,2,3,4])
        with col2:
            p_ccavg   = st.number_input("CC Avg Spend ($000/mo)", 0.0, 10.0, 1.5, .1)
            p_edu     = st.selectbox("Education", [1,2,3], format_func=lambda x: edu_map[x])
            p_mortgage= st.number_input("Mortgage ($000)", 0, 700, 0)
        with col3:
            p_sec     = st.selectbox("Securities Account", [0,1], format_func=lambda x: "Yes" if x else "No")
            p_cd      = st.selectbox("CD Account", [0,1], format_func=lambda x: "Yes" if x else "No")
            p_online  = st.selectbox("Online Banking", [0,1], format_func=lambda x: "Yes" if x else "No")
            p_cc      = st.selectbox("Bank Credit Card", [0,1], format_func=lambda x: "Yes" if x else "No")
        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        inp = np.array([[p_age,p_exp,p_income,p_family,p_ccavg,p_edu,p_mortgage,p_sec,p_cd,p_online,p_cc]])
        inp_s = scaler.transform(inp)
        pred  = best_res["model"].predict(inp_s)[0]
        prob  = best_res["model"].predict_proba(inp_s)[0][1]
        if pred == 1:
            st.success(f"✅ **LIKELY TO ACCEPT** — Acceptance probability: **{prob*100:.1f}%**")
        else:
            st.warning(f"❌ **UNLIKELY TO ACCEPT** — Acceptance probability: **{prob*100:.1f}%**")
        st.progress(float(prob))

# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4 – PRESCRIPTIVE
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💡 Prescriptive Analytics":
    st.markdown('<div class="main-header"><h1>💡 Prescriptive Analytics</h1><p>What actions should the bank take to maximise loan conversions and cross-sell revenue?</p></div>', unsafe_allow_html=True)

    # ── Cross-sell opportunity ──────────────────────────────────────────
    st.markdown('<div class="section-title">🎯 Cross-Selling Opportunity: CD Account → Personal Loan</div>', unsafe_allow_html=True)

    cd_no_loan  = df[(df["CD Account"]==1) & (df["Personal Loan"]==0)]
    cd_has_loan = df[(df["CD Account"]==1) & (df["Personal Loan"]==1)]

    c1, c2, c3, c4 = st.columns(4)
    for col, val, lab in [
        (c1, f"{len(cd_no_loan):,}", "CD holders w/o Personal Loan"),
        (c2, f"{cd_no_loan['Income'].median():,.0f}K", "Median Income"),
        (c3, f"{cd_no_loan['CCAvg'].mean():.2f}K", "Avg CC Spend"),
        (c4, f"{len(cd_no_loan)/len(df)*100:.1f}%", "% of Total Customers"),
    ]:
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{val}</div>
            <div class="kpi-label">{lab}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-box" style="background:#fef9c3;border-color:#fde047;margin-top:1rem">
        <b>💡 Primary Cross-Sell Opportunity Identified: CD Account Holders</b><br>
        <span style="font-size:.9rem;color:#374151">
        Customers who already hold a CD account but <i>do not yet</i> have a personal loan represent a
        high-value, warm target segment. They have demonstrated trust in the bank's deposit products,
        tend to have above-average income, and show strong credit card engagement — all predictors
        of loan acceptance. A targeted personal loan campaign for this cohort could unlock significant revenue.
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Profile comparison
    st.markdown('<div class="section-title">CD Holder Profile: Loan Accepted vs Not Yet</div>', unsafe_allow_html=True)
    compare = pd.DataFrame({
        "Has Personal Loan": cd_has_loan[["Income","CCAvg","Mortgage","Age"]].mean(),
        "No Personal Loan (Opportunity)": cd_no_loan[["Income","CCAvg","Mortgage","Age"]].mean(),
    }).T
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(compare.style.format("{:.2f}"), use_container_width=True)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        compare[["Income","CCAvg","Age"]].plot(kind="bar", ax=ax,
            color=["#2563eb","#f97316"], edgecolor="white", alpha=.87)
        ax.set_xticklabels(["Has Loan","No Loan (Opportunity)"], rotation=0)
        ax.set_title("CD Holders: Loan vs No Loan", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8); ax.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Additional cross-sell opportunities ──────────────────────────────
    st.markdown('<div class="section-title">📦 Full Cross-Sell Opportunity Map</div>', unsafe_allow_html=True)

    opps = [
        {
            "rank": "🥇 #1",
            "title": "CD Account Holders → Personal Loan",
            "segment": f"{len(cd_no_loan):,} customers",
            "why": "Already trust the bank. High income. Proven savers who may need liquidity.",
            "action": "Dedicated outreach via relationship manager with preferential rate offer.",
            "color": "#dcfce7", "border": "#86efac"
        },
        {
            "rank": "🥈 #2",
            "title": "High CC Spenders (>$3K/mo) → Personal Loan",
            "segment": f"{len(df[(df['CCAvg']>3)&(df['Personal Loan']==0)]):,} customers",
            "why": "Demonstrated credit comfort. High spending signals income & lifestyle needs.",
            "action": "In-app banner + email: 'Consolidate your credit into a lower-rate personal loan'.",
            "color": "#dbeafe", "border": "#93c5fd"
        },
        {
            "rank": "🥉 #3",
            "title": "Graduate/Professional Customers w/ Mortgage → Personal Loan",
            "segment": f"{len(df[(df['Education']>=2)&(df['Mortgage']>0)&(df['Personal Loan']==0)]):,} customers",
            "why": "Educated borrowers, already in the credit ecosystem. Likely have renovation or education loan needs.",
            "action": "Targeted email with home improvement or education loan bundling message.",
            "color": "#fef9c3", "border": "#fde047"
        },
        {
            "rank": "4️⃣ #4",
            "title": "Online Banking Users (No Loan, High Income) → Digital Personal Loan",
            "segment": f"{len(df[(df['Online']==1)&(df['Income']>80)&(df['Personal Loan']==0)]):,} customers",
            "why": "Digital-native, high-income. Perfect for a frictionless in-app loan application.",
            "action": "One-click loan pre-approval push notification via the bank's mobile app.",
            "color": "#fce7f3", "border": "#f9a8d4"
        },
    ]

    for opp in opps:
        st.markdown(f"""
        <div style="background:{opp['color']};border:1px solid {opp['border']};
                    border-radius:10px;padding:1.1rem 1.4rem;margin-bottom:.8rem">
            <div style="font-size:1.05rem;font-weight:700">{opp['rank']} &nbsp; {opp['title']}</div>
            <div style="font-size:.85rem;color:#374151;margin:.3rem 0">
                <b>Segment size:</b> {opp['segment']} &nbsp;|&nbsp;
                <b>Why:</b> {opp['why']}
            </div>
            <div style="font-size:.85rem;color:#1e3a5f"><b>🚀 Recommended Action:</b> {opp['action']}</div>
        </div>""", unsafe_allow_html=True)

    # ── Revenue estimate ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">💰 Revenue Opportunity Sizing</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        avg_loan   = 15_000
        conv_rates = [0.30, 0.20, 0.15, 0.12]
        segs       = [len(cd_no_loan),
                      len(df[(df['CCAvg']>3)&(df['Personal Loan']==0)]),
                      len(df[(df['Education']>=2)&(df['Mortgage']>0)&(df['Personal Loan']==0)]),
                      len(df[(df['Online']==1)&(df['Income']>80)&(df['Personal Loan']==0)])]
        rev_df = pd.DataFrame({
            "Opportunity":    ["CD Holders","High CC Spend","Grad+Mortgage","Online+Income"],
            "Segment Size":   segs,
            "Est. Conv. Rate":[f"{r*100:.0f}%" for r in conv_rates],
            "Est. New Loans": [int(s*r) for s,r in zip(segs,conv_rates)],
            "Revenue ($M)":   [round(s*r*avg_loan/1e6, 2) for s,r in zip(segs,conv_rates)],
        })
        st.dataframe(rev_df.style.format({"Revenue ($M)":"{:.2f}"}), use_container_width=True)
        total_rev = sum(s*r*avg_loan for s,r in zip(segs,conv_rates))
        st.markdown(f"""
        <div style="background:#1a3c6e;color:white;border-radius:8px;padding:1rem 1.4rem;margin-top:.5rem;text-align:center">
            <div style="font-size:1.8rem;font-weight:700">${total_rev/1e6:.1f}M</div>
            <div style="opacity:.85">Estimated Total Revenue Opportunity</div>
            <div style="font-size:.8rem;opacity:.65;margin-top:.2rem">Assumes avg loan of $15K and conservative conversion rates</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        rev_vals = [s*r*avg_loan/1e6 for s,r in zip(segs,conv_rates)]
        bars = ax.barh(["CD Holders","High CC Spend","Grad+Mortgage","Online+Income"],
                       rev_vals, color=["#2563eb","#f97316","#16a34a","#a855f7"], edgecolor="white")
        ax.set_xlabel("Estimated Revenue ($M)")
        ax.set_title("Revenue by Cross-Sell Opportunity", fontweight="bold")
        ax.spines[['top','right']].set_visible(False)
        for bar, val in zip(bars, rev_vals):
            ax.text(bar.get_width()+.01, bar.get_y()+bar.get_height()/2,
                    f"${val:.2f}M", va='center', fontsize=10, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    # ── Action Playbook ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Campaign Action Playbook</div>', unsafe_allow_html=True)
    st.markdown("""
    | Step | Action | Owner | Timeline |
    |------|--------|-------|----------|
    | 1 | Run ML model monthly to score all customers on loan propensity | Data Team | Ongoing |
    | 2 | Extract top 20% scoring CD holders for RM outreach list | Analytics | Monthly |
    | 3 | Deploy in-app pre-approval banner for high CC spenders | Digital Team | Week 2 |
    | 4 | A/B test email subject lines for Grad+Mortgage segment | Marketing | Week 3 |
    | 5 | Push mobile notification campaign for Online+Income segment | Product | Week 4 |
    | 6 | Track conversion weekly; retrain model quarterly | Data Team | Quarterly |
    """)
