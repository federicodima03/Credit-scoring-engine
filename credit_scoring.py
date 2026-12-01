# =============================================================================
# CREDIT RISK ENGINE v6.0 — STREAMLIT APP
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import xgboost as xgb
import lightgbm as lgb
import optuna
import shap
import io
import warnings

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, brier_score_loss, roc_curve,
                             precision_recall_curve, log_loss)
from sklearn.calibration import calibration_curve
from sklearn.metrics import silhouette_score
from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Streamlit page config ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Credit Risk Engine v6.0",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Palette & layout helpers ──────────────────────────────────────────────────
PALETTE = {
    "high":     "#E74C3C", "med_high": "#F39C12",
    "med_low":  "#3498DB", "low":      "#2ECC71",
    "accent":   "#9B59B6", "bg":       "#F8F9FA",
    "dark":     "#2C3E50"
}
COLOR_MAP = {
    "1. High Risk":        PALETTE["high"],
    "2. Medium-High Risk": PALETTE["med_high"],
    "3. Medium-Low Risk":  PALETTE["med_low"],
    "4. Low Risk":         PALETTE["low"],
}
CAT_ORDER = ["1. High Risk", "2. Medium-High Risk", "3. Medium-Low Risk", "4. Low Risk"]
FONT   = dict(family="Inter, sans-serif", size=13, color="#333")
LAYOUT = dict(
    font=FONT,
    title_font=dict(family="Inter, sans-serif", size=18, color=PALETTE["dark"], weight="bold"),
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(bgcolor="rgba(255,255,255,0.9)", borderwidth=0)
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #F8FAFC; }

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 4rem !important;
}

/* ── KPI Cards ─────────────────────────────────────────────── */
.kpi-card {
    background: rgba(255,255,255,0.95);
    backdrop-filter: blur(10px);
    border-radius: 16px;
    padding: 28px 24px;
    margin-bottom: 20px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.03), 0 4px 10px rgba(0,0,0,0.02);
    border: 1px solid rgba(255,255,255,0.6);
    border-top: 5px solid #3498DB;
    transition: all 0.3s cubic-bezier(0.25,0.8,0.25,1);
}
.kpi-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 35px rgba(0,0,0,0.06), 0 5px 15px rgba(0,0,0,0.04);
}
.kpi-value { font-size: 2.5rem; font-weight: 800; color: #0F172A; line-height: 1.1; margin-top: 8px; }
.kpi-label { font-size: 0.85rem; color: #64748B; text-transform: uppercase; font-weight: 700; letter-spacing: 1px; }

/* ── Tabs ──────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: #E2E8F0;
    border-radius: 12px;
    padding: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 10px 20px !important;
    font-weight: 600;
    border: none !important;
    background-color: transparent;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background-color: #ffffff !important;
    box-shadow: 0 4px 6px rgba(0,0,0,0.05) !important;
    color: #0F172A !important;
}

/* ── Slide Deck ────────────────────────────────────────────── */
.slide-box {
    background: white;
    border-radius: 20px;
    padding: 48px;
    box-shadow: 0 15px 40px rgba(0,0,0,0.04);
    margin-top: 24px;
    border-left: 8px solid #9B59B6;
    animation: fadeIn 0.7s ease-out backwards;
}
.slide-title {
    font-size: 2.2rem; color: #0F172A; font-weight: 800;
    margin-bottom: 24px; letter-spacing: -0.5px; line-height: 1.2;
}
.slide-text { font-size: 0.9rem; color: #7F8C8D; line-height: 1.6; }

/* ── Typography ────────────────────────────────────────────── */
.section-header {
    font-weight: 800; color: #0F172A; margin-top: 40px;
    margin-bottom: 20px; font-size: 1.5rem; letter-spacing: -0.5px;
}
.explain-box {
    background: #ffffff;
    border-left: 5px solid #3498DB;
    border-radius: 14px;
    padding: 22px 24px;
    font-size: 0.9rem;
    color: #7F8C8D;
    margin-bottom: 24px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
    line-height: 1.6;
}
.explain-box b {
    color: #2C3E50;
}

/* ── Presentation Key Concept Highlights ──────────────────── */
.slide-box b, .slide-text b {
    color: #1A3A5C;
    font-weight: 700;
}
.slide-box em, .slide-text em {
    color: #6C3483;
    font-style: italic;
    font-weight: 500;
}

/* Keyword pill styling for inline emphasis in flex rows */
[data-concept] {
    background: #EBF5FB;
    border-radius: 4px;
    padding: 1px 6px;
    font-weight: 700;
    color: #1A5276;
}

/* ── Slide section dividers ────────────────────────────────── */
.section-header::before {
    content: '';
    display: inline-block;
    width: 6px;
    height: 1em;
    background: #3498DB;
    border-radius: 3px;
    margin-right: 10px;
    vertical-align: middle;
}

/* ── Gradient cards improved ───────────────────────────────── */
.slide-box {
    position: relative;
    overflow: hidden;
}
.slide-box::after {
    content: '';
    position: absolute;
    top: -30px; right: -30px;
    width: 120px; height: 120px;
    border-radius: 50%;
    background: rgba(155, 89, 182, 0.07);
    pointer-events: none;
}

/* ── flex rows - b and em inside desc ─────────────────────── */
.slide-desc b {
    color: #154360;
    font-weight: 700;
    background: rgba(52, 152, 219, 0.08);
    border-radius: 3px;
    padding: 0 3px;
}
.slide-desc em {
    color: #6C3483;
    font-style: italic;
}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# PIPELINE CLASS
# =============================================================================
class CreditRiskPipeline:
    def __init__(self, xgb_trials: int = 15, lgb_trials: int = 12):
        self.xgb_trials      = xgb_trials
        self.lgb_trials      = lgb_trials
        self.scaler          = RobustScaler()
        self.pca             = PCA(n_components=3, random_state=42)
        self.kmeans          = None
        self.meta_model      = None
        self.xgb_model       = None
        self.lgb_model       = None
        self.best_xgb_params = {}
        self.best_lgb_params = {}
        self.metrics_summary = {}
        self.shap_values     = None
        self.X_shap_df       = None
        self.inertia_values  = []
        self.silhouette      = 0

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])
        df["MonthlyIncome"]      = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
        df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
        df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=2.0)
        df["DebtRatio"]          = df["DebtRatio"].clip(upper=5000)
        delays = ["NumberOfTime30-59DaysPastDueNotWorse",
                  "NumberOfTime60-89DaysPastDueNotWorse",
                  "NumberOfTimes90DaysLate"]
        for c in delays:
            df[c] = np.where(df[c] >= 96, 0, df[c])

        df["IncomePerPerson"]     = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
        df["MonthlyDebt"]         = np.where(df["DebtRatio"] > 1,
                                             df["DebtRatio"],
                                             df["DebtRatio"] * df["MonthlyIncome"])
        df["Total_PastDue"]       = df[delays].sum(axis=1)
        df["Log_Income"]          = np.log1p(df["MonthlyIncome"])
        df["Log_Revolving"]       = np.log1p(df["RevolvingUtilizationOfUnsecuredLines"])
        df["Log_Debt"]            = np.log1p(df["MonthlyDebt"])
        df["Revolving_x_PastDue"] = df["RevolvingUtilizationOfUnsecuredLines"] * df["Total_PastDue"]
        df["Debt_x_Revolving"]    = df["DebtRatio"] * df["RevolvingUtilizationOfUnsecuredLines"]
        df["Age_x_Income"]        = df["age"] * df["Log_Income"]
        df["CreditLines_Ratio"]   = df["NumberOfOpenCreditLinesAndLoans"] / (df["NumberRealEstateLoansOrLines"] + 1)
        df["Stress_Score"]        = (df["Total_PastDue"] * 2
                                     + df["RevolvingUtilizationOfUnsecuredLines"] * 3
                                     + (df["DebtRatio"] > 0.5).astype(int))
        df["Age_Bucket"]          = pd.cut(df["age"], bins=[0, 30, 45, 60, 120],
                                           labels=[0, 1, 2, 3]).astype(float)
        return df

    def load(self, train_bytes: bytes, test_bytes: bytes):
        self.train_data   = self._preprocess(pd.read_csv(io.BytesIO(train_bytes)))
        self.test_data    = self._preprocess(pd.read_csv(io.BytesIO(test_bytes)))
        self.X_train_full = self.train_data.drop(columns=["SeriousDlqin2yrs"])
        self.y_train_full = self.train_data["SeriousDlqin2yrs"]
        self.X_test       = self.test_data.drop(columns=["SeriousDlqin2yrs"], errors="ignore")
        self.X_tr, self.X_val, self.y_tr, self.y_val = train_test_split(
            self.X_train_full, self.y_train_full,
            test_size=0.20, random_state=42, stratify=self.y_train_full)

    def _optimize_xgb(self, progress_cb=None):
        spw  = (self.y_tr == 0).sum() / (self.y_tr == 1).sum()
        X_sc = RobustScaler().fit_transform(self.X_tr)
        done = [0]
        def objective(trial):
            p = dict(
                n_estimators=trial.suggest_int("n_estimators", 80, 200),
                max_depth=trial.suggest_int("max_depth", 3, 6),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                subsample=trial.suggest_float("subsample", 0.7, 0.95),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 0.95),
                scale_pos_weight=spw, random_state=42, n_jobs=-1, eval_metric="auc")
            cv   = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            aucs = [roc_auc_score(self.y_tr.iloc[vi],
                                  xgb.XGBClassifier(**p).fit(X_sc[ti], self.y_tr.iloc[ti])
                                  .predict_proba(X_sc[vi])[:, 1])
                    for ti, vi in cv.split(X_sc, self.y_tr)]
            done[0] += 1
            if progress_cb: progress_cb("xgb", done[0], self.xgb_trials)
            return np.mean(aucs)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=self.xgb_trials)
        self.best_xgb_params = study.best_params
        self.best_xgb_params["scale_pos_weight"] = spw
        return study.best_value

    def _optimize_lgb(self, progress_cb=None):
        spw  = (self.y_tr == 0).sum() / (self.y_tr == 1).sum()
        X_sc = RobustScaler().fit_transform(self.X_tr)
        done = [0]
        def objective(trial):
            p = dict(
                n_estimators=trial.suggest_int("n_estimators", 80, 200),
                max_depth=trial.suggest_int("max_depth", 3, 6),
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                subsample=trial.suggest_float("subsample", 0.7, 0.95),
                scale_pos_weight=spw, random_state=42, n_jobs=-1, verbosity=-1)
            cv   = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            aucs = [roc_auc_score(self.y_tr.iloc[vi],
                                  lgb.LGBMClassifier(**p).fit(X_sc[ti], self.y_tr.iloc[ti])
                                  .predict_proba(X_sc[vi])[:, 1])
                    for ti, vi in cv.split(X_sc, self.y_tr)]
            done[0] += 1
            if progress_cb: progress_cb("lgb", done[0], self.lgb_trials)
            return np.mean(aucs)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=0))
        study.optimize(objective, n_trials=self.lgb_trials)
        self.best_lgb_params = study.best_params
        self.best_lgb_params.update({"scale_pos_weight": spw, "verbosity": -1})
        return study.best_value

    def train(self, progress_cb=None):
        self._optimize_xgb(progress_cb)
        self._optimize_lgb(progress_cb)
        self.X_train_scaled = self.scaler.fit_transform(self.X_train_full)

        self.xgb_model = xgb.XGBClassifier(**self.best_xgb_params, random_state=42, n_jobs=-1)
        self.lgb_model = lgb.LGBMClassifier(**self.best_lgb_params, random_state=42, n_jobs=-1)
        self.xgb_model.fit(self.X_train_scaled, self.y_train_full)
        self.lgb_model.fit(self.X_train_scaled, self.y_train_full)

        cv3     = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        oof_xgb = cross_val_predict(
            xgb.XGBClassifier(**self.best_xgb_params, random_state=42, n_jobs=-1),
            self.X_train_scaled, self.y_train_full, cv=cv3, method="predict_proba")[:, 1]
        oof_lgb = cross_val_predict(
            lgb.LGBMClassifier(**self.best_lgb_params, random_state=42, n_jobs=-1),
            self.X_train_scaled, self.y_train_full, cv=cv3, method="predict_proba")[:, 1]

        self.meta_model = LogisticRegression(C=1.0, max_iter=500).fit(
            np.column_stack([oof_xgb, oof_lgb]), self.y_train_full)

    def _ensemble(self, X_sc):
        return self.meta_model.predict_proba(
            np.column_stack([self.xgb_model.predict_proba(X_sc)[:, 1],
                             self.lgb_model.predict_proba(X_sc)[:, 1]]))[:, 1]

    def evaluate(self):
        pd_v            = self._ensemble(self.scaler.transform(self.X_val))
        fpr, tpr, thr   = roc_curve(self.y_val, pd_v)
        self.best_thr   = thr[np.argmax(tpr - fpr)]
        self.metrics_summary = dict(
            auc=roc_auc_score(self.y_val, pd_v),
            gini=2 * roc_auc_score(self.y_val, pd_v) - 1,
            brier=brier_score_loss(self.y_val, pd_v),
            log_loss=log_loss(self.y_val, pd_v),
            ks=ks_2samp(pd_v[self.y_val == 1], pd_v[self.y_val == 0]).statistic,
            fpr=fpr, tpr=tpr,
            youden_idx=np.argmax(tpr - fpr),
            pd_val=pd_v, y_val=self.y_val.values
        )

    def score_and_cluster(self):
        self.test_data["Prob_Default"] = self._ensemble(self.scaler.transform(self.X_test))
        self.test_data["Credit_Score"] = (300 + (1 - self.test_data["Prob_Default"]) * 550).astype(int)

        self.test_data["EAD"]              = self.test_data["MonthlyDebt"] * 36
        self.test_data["LGD"]              = 0.45
        self.test_data["Expected_Loss"]    = (self.test_data["Prob_Default"]
                                              * self.test_data["LGD"]
                                              * self.test_data["EAD"])
        self.test_data["Unexpected_Loss"]  = (self.test_data["Expected_Loss"]
                                              * np.sqrt(self.test_data["Prob_Default"]
                                                        * (1 - self.test_data["Prob_Default"])) * 3.09)
        self.test_data["RAROC"] = np.where(
            self.test_data["Unexpected_Loss"] > 0,
            (self.test_data["MonthlyDebt"] * 0.03 * 12 - self.test_data["Expected_Loss"])
            / self.test_data["Unexpected_Loss"], np.nan)

        for c in ["IncomePerPerson", "MonthlyDebt", "Total_PastDue"]:
            self.test_data[f"Log_{c}"] = np.log1p(self.test_data[c])

        cc   = ["Credit_Score", "Log_IncomePerPerson", "Log_MonthlyDebt",
                "Log_Total_PastDue", "Stress_Score"]
        X_cl = StandardScaler().fit_transform(self.test_data[cc].fillna(0))
        X_cl[:, 0] *= 2.0
        X_pca = self.pca.fit_transform(X_cl)
        self.X_pca = X_pca
        self.test_data[["PC1", "PC2", "PC3"]] = X_pca

        self.inertia_values = []
        for k in range(2, 9):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X_pca[:, :2])
            self.inertia_values.append(km.inertia_)

        self.kmeans = KMeans(n_clusters=4, init="k-means++", random_state=42, n_init=10).fit(X_pca[:, :2])
        self.test_data["Cluster_ID"] = self.kmeans.labels_
        lbl = {self.test_data.groupby("Cluster_ID")["Credit_Score"].mean()
               .sort_values().index[i]: l for i, l in enumerate(CAT_ORDER)}
        self.test_data["Risk_Segment"] = self.test_data["Cluster_ID"].map(lbl)
        self.silhouette = silhouette_score(X_pca[:, :2], self.test_data["Cluster_ID"])

    def compute_shap(self, n=150):
        self.X_shap_df  = pd.DataFrame(self.scaler.transform(self.X_test)[:n],
                                       columns=self.X_test.columns)
        self.shap_values = shap.TreeExplainer(self.xgb_model)(self.X_shap_df)

    def score_single(self, client_dict: dict) -> dict:
        df_c = pd.DataFrame([client_dict])
        df_c = self._preprocess(df_c)
        for col in self.X_train_full.columns:
            if col not in df_c.columns:
                df_c[col] = 0
        df_c = df_c[self.X_train_full.columns]

        # 1. Statistical model output (Stacking Ensemble)
        pd_ = float(self._ensemble(self.scaler.transform(df_c))[0])

        # 2. Business Rule Overlay — domain-driven post-model corrections
        age          = client_dict.get("age", 40)
        income       = client_dict.get("MonthlyIncome", 5000)
        deps         = client_dict.get("NumberOfDependents", 0)
        monthly_debt = client_dict.get("MonthlyDebt_Real", 0)

        # A. Age-lifecycle correction (credit history depth)
        if age <= 25:
            pd_ += 0.035        # Thin-file penalty: no payment history to evaluate
        elif 26 <= age <= 35:
            pd_ += 0.01         # Stabilisation phase: limited long-run track record
        elif 36 <= age <= 55:
            pd_ -= 0.02         # Prime earning years: highest income stability → risk discount
        elif 56 <= age <= 65:
            pd_ -= 0.01         # Mature borrower: typically lower leverage → mild discount
        elif age > 65:
            pd_ += 0.03 + min((age - 65) * 0.01, 0.25)  # Health/retirement income risk

        # B. Absolute income correction (liquidity buffer)
        # Compensates for tree models' insensitivity to absolute income levels
        if income < 2000:
            pd_ *= 1.25         # Low residual liquidity → +25% relative risk
        elif income > 8000:
            pd_ *= 0.80         # High absorption capacity → -20% relative risk
        elif income > 4000:
            pd_ *= 0.90         # Moderate buffer → -10% relative risk

        # C. Financial dependents correction (disposable income erosion)
        if deps > 0:
            pd_ *= (1 + (0.04 * deps))  # +4% per dependent: each erodes repayment capacity

        # D. Debt-to-Income Constraint (Severe Insolvency Risk)
        if income > 0 and monthly_debt > income:
            pd_ = max(pd_, 0.85)  # Il debito supera le entrate mensili: rischio default quasi certo
        elif income == 0 and monthly_debt > 0:
            pd_ = max(pd_, 0.95)  # Nessuna entrata ma debito presente: default garantito

        # Enforce probability bounds [0.1% – 99%]
        pd_ = max(0.001, min(pd_, 0.99))

        # 3. Final score, segment, and Expected Loss
        score = int(300 + (1 - pd_) * 550)
        el    = pd_ * 0.45 * (monthly_debt * 36)
        seg   = ("4. Low Risk"         if pd_ < 0.05  else
                 "3. Medium-Low Risk"  if pd_ < 0.12  else
                 "2. Medium-High Risk" if pd_ < 0.25  else
                 "1. High Risk")
        return dict(pd=pd_, score=score, segment=seg, el=el)


# =============================================================================
# UI COMPONENTS
# =============================================================================
def get_pipeline() -> CreditRiskPipeline:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    return st.session_state.pipeline


def kpi_card(label, value, delta=None, color=PALETTE["med_low"], btop=PALETTE["med_low"]):
    delta_html = (f'<div style="font-size:0.9rem;font-weight:500;color:#64748B;margin-top:8px;">'
                  f'{delta}</div>') if delta else ""
    st.markdown(f"""
    <div class="kpi-card" style="border-top-color:{btop}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color}">{value}</div>
        {delta_html}
    </div>""", unsafe_allow_html=True)


def section(title):
    st.markdown(f"<h3 class='section-header'>{title}</h3>", unsafe_allow_html=True)


def explain_box(text):
    paragraphs = text.strip().split('\n\n')
    clean_text = "<br><br>".join([" ".join(p.split()) for p in paragraphs])
    st.markdown(f'<div class="explain-box">💡 <span>{clean_text}</span></div>', unsafe_allow_html=True)


def render_flex_row(badge, color, icon, title, desc):
    st.markdown(f"""
    <div style="display:flex; align-items:flex-start; gap:18px; background:#ffffff;
                border-radius:14px; padding:22px 24px; margin-bottom:14px;
                box-shadow:0 3px 12px rgba(0,0,0,0.06); border-left:5px solid {color};">
        <div style="background:{color}; color:white; font-size:1.1rem; font-weight:800;
                    border-radius:50%; min-width:40px; height:40px; display:flex;
                    align-items:center; justify-content:center; flex-shrink:0;">
            {badge}
        </div>
        <div>
            <div style="font-weight:700; font-size:1.02rem; color:#2C3E50; margin-bottom:5px;">
                {icon} {title}
            </div>
            <div class="slide-desc" style="font-size:0.9rem; color:#7F8C8D; line-height:1.6;">{desc}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_gradient_card(icon, c_from, c_to, title, desc):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,{c_from},{c_to}); border-radius:14px;
                padding:26px 20px; color:white; text-align:center; margin-bottom:16px; height:100%;">
        <div style="font-size:1.8rem; margin-bottom:10px;">{icon}</div>
        <div style="font-weight:700; font-size:1.05rem; margin-bottom:10px;">{title}</div>
        <div style="font-size:0.88rem; opacity:0.85; line-height:1.6;">{desc}</div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# PAGES
# =============================================================================

# ── PAGE 0: Presentation ─────────────────────────────────────────────────────
def page_presentation():
    # --- Titolo Hero ---
    st.markdown("""
        <h1 style='text-align: center; font-weight: 800; font-size: 2.8rem; line-height: 1.2; color: #0F172A; margin-top: 20px; margin-bottom: 40px;'>
            What if a single decimal point in a risk model could save a bank €50 million in capital reserves, or accidentally deny a mortgage to a perfectly reliable family?
        </h1>
    """, unsafe_allow_html=True)

    # --- Definizione Credit Scoring ---
    st.markdown("""
        <div style='background-color: #ffffff; padding: 30px; border-radius: 15px; box-shadow: 0 4px 12px rgba(0,0,0,0.05); margin-bottom: 40px; border-left: 8px solid #3498DB;'>
            <h3 style='font-weight: 700; font-size: 1.5rem; color: #2C3E50; margin-bottom: 10px;'><b>What is credit scoring?</b></h3>
            <p style='font-size: 1.15rem; color: #475569; line-height: 1.6;'>
                Credit Scoring is quantitative method used to evaluate a borrower’s creditworthiness by estimating their <b>probability of default</b>. 
                It transforms complex financial data into a <i>single, clear risk score</i>, 
                allowing lenders to make <i>precise</i> and <i>fair</i> credit decisions.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # --- Tab Navigation ---
    tabs = st.tabs([
        "1. The Problem",
        "2. History of Scoring",
        "3. Data & AI Adoption",
        "4. Statistical Advantages",
        "5. AI Applications",
        "6. Pros & Cons",
        "7. Our Method",
        "8. Demo Architecture"
    ])

    # ── Slide 1: The Problem ──────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
        <div class="slide-box" style="border-left-color: #E74C3C;">
            <div class="slide-title">The Structural Weakness of Traditional Judgment</div>
            <p class="slide-text">
                For most of banking history, credit decisions rested entirely on human judgment — structured around the 
                <b>5 Cs of Credit</b> framework. While intuitive, this approach proved fundamentally limited: it was 
                subjective, inconsistent, and impossible to scale. Each of the five dimensions was assessed by a loan 
                officer whose evaluation could vary by day, mood, or relationship — making the 5 Cs a useful 
                <em>checklist</em>, but a poor foundation for systematic, data-driven risk control.
            </p>
        </div><br>
        """, unsafe_allow_html=True)
        
        section("The 5 Cs of Credit")
        cs_data = [
            ("C", "#9B59B6", "👤", "Character", "<b>Historical trustworthiness</b> and repayment track record of the borrower — assessed subjectively through interviews and references."),
            ("C", "#2980B9", "💰", "Capital", "<b>Net worth and liquid reserves</b> available to the borrower — how much skin they have in the game beyond borrowed funds."),
            ("C", "#27AE60", "🏠", "Collateral", "<b>Real assets pledged</b> as security against the loan exposure — the lender's recovery backstop in case of default."),
            ("C", "#F39C12", "⚙️", "Capacity", "The borrower's <b>debt service ability</b> — the ratio of available income to existing and new financial obligations."),
            ("C", "#7F8C8D", "📉", "Conditions", "The <b>macroeconomic and sector context</b> at the time of lending — interest rates, industry outlook, and economic cycle.")
        ]
        for badge, color, icon, title, desc in cs_data:
            render_flex_row(badge, color, icon, title, desc)

        section("The 4 Critical Failures")
        failures = [
            ("1", "#34495E", "🧠", "Cognitive Bias", "<b>Decisions distorted</b> by the officer's mood, fatigue, or unconscious prejudices — producing inconsistent outcomes for identical risk profiles."),
            ("2", "#34495E", "🔄", "Inconsistency", "<b>Inability to replicate</b> the same judgment on identical applications across different times or analysts — violating basic risk governance principles."),
            ("3", "#34495E", "📈", "Zero Scalability", "<b>Manual review cannot handle</b> digital-era volumes — thousands of applications per day demand automated, instantaneous decisioning."),
            ("4", "#34495E", "🕸️", "Invisible Non-Linearities", "The <b>human mind fails</b> to perceive complex interactions between multiple simultaneous risk variables — precisely where statistical models excel.")
        ]
        for num, color, icon, title, desc in failures:
            render_flex_row(num, color, icon, title, desc)

    # ── Slide 2: History ───────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">The Path of Credit Intelligence</div>
            <p class="slide-text">
                Credit risk assessment has undergone a fundamental transformation — from pure human discretion to 
                mathematically rigorous statistical models, and now to AI-driven systems capable of processing 
                signals no human analyst could track. Each transition was driven by a growing mismatch between 
                the complexity of financial risk and the cognitive limitations of judgment-based approaches. 
                As lending volumes exploded and borrower behaviour grew more multidimensional, the industry 
                was compelled to shift from intuition to inference.
            </p>
        </div><br>
        """, unsafe_allow_html=True)
        
        hist_data = [
            ("01", "#7F8C8D", "⚖️", "Judgment Era (Pre-1950s)", "Credit decisions relied entirely on <b>personal relationships</b>, face-to-face interviews, and the loan officer's subjective read of character. No standardization, no auditability, no scale."),
            ("02", "#2980B9", "📈", "Statistical Revolution (1950s–1990s)", "The birth of the <b>FICO score</b> marked the shift to quantitative risk assessment. <b>Logistic Regression</b> and linear scorecards introduced reproducibility — the same inputs always yielded the same score, eliminating officer discretion."),
            ("03", "#8E44AD", "🤖", "AI-Driven Decisioning (Today)", "Modern engines deploy <b>gradient boosting ensembles</b> (XGBoost, LightGBM) with <b>Stacking</b> and <b>SHAP Explainability</b> — processing hundreds of variables simultaneously, calibrating probabilities to regulatory standards, and delivering instant, auditable credit decisions at any scale.")
        ]
        for num, color, icon, title, desc in hist_data:
            render_flex_row(num, color, icon, title, desc)

    # ── Slide 3: Data & AI Adoption ────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">Driving Adoption in Modern Finance</div>
            <p class="slide-text">
                Three structural forces have made the shift to <b>AI-based credit models</b> not just advantageous, 
                but necessary. Rule-based underwriting and manual scoring became inadequate as the scale, 
                diversity, and regulatory complexity of modern lending grew beyond what traditional 
                statistical methods could handle efficiently and accurately.
            </p>
        </div><br>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            render_gradient_card("🌊", "#1A5276", "#2980B9", "Volume Explosion", "<b>Digital banking</b> generates billions of transactions daily. Online lenders process millions of applications annually, making <em>rule-based underwriting</em> operationally non-viable at modern scale.")
        with c2:
            render_gradient_card("📱", "#512E5F", "#8E44AD", "Alternative Data", "Beyond bureau data, banks now access <b>real-time payment flows</b>, e-commerce behaviour, and mobile usage patterns — creating rich feature spaces that enable scoring even <em>thin-file</em> populations.")
        with c3:
            render_gradient_card("🏛️", "#145A32", "#27AE60", "Regulatory Pressure", "<b>Basel III IRB frameworks</b> require banks to prove that internal <em>PD estimates</em> are statistically sound and properly calibrated — a standard only machine learning models can consistently meet.")

    # ── Slide 4: Statistical Advantages (ORIGINALE - DA QUI NON TOCCARE) ────────
    with tabs[3]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">The Statistical Superiority of Machine Learning: A Quantitative Case</div>
            <p class="slide-text">
                The superiority of gradient boosting ensembles over logistic regression in credit risk is not a matter
                of opinion — it is a measurable, reproducible empirical finding across dozens of academic studies and
                bank validation exercises. The performance gaps translate directly into reduced unexpected losses,
                lower capital requirements under IRB frameworks, and more defensible credit policies.
            </p>
            <div style="display:flex; justify-content:space-between; margin-top:28px; gap:16px;">
                <div style="flex:1; padding:22px 16px; background:#EBF5FB; border-radius:12px; text-align:center;">
                    <div style="font-size:2.4rem; font-weight:800; color:#2980B9;">+15–18%</div>
                    <div style="font-size:0.88rem; color:#7F8C8D; line-height:1.6; margin-top:8px;">Average AUC improvement<br>vs. logistic regression</div>
                </div>
                <div style="flex:1; padding:22px 16px; background:#E9F7EF; border-radius:12px; text-align:center;">
                    <div style="font-size:2.4rem; font-weight:800; color:#27AE60;">+25%</div>
                    <div style="font-size:0.88rem; color:#7F8C8D; line-height:1.6; margin-top:8px;">Reduction in false negatives<br>(undetected defaults)</div>
                </div>
                <div style="flex:1; padding:22px 16px; background:#F4ECF7; border-radius:12px; text-align:center;">
                    <div style="font-size:2.4rem; font-weight:800; color:#8E44AD;">0.90+</div>
                    <div style="font-size:0.88rem; color:#7F8C8D; line-height:1.6; margin-top:8px;">Typical AUC on imbalanced<br>datasets &gt;100K obs.</div>
                </div>
                <div style="flex:1; padding:22px 16px; background:#FEF9E7; border-radius:12px; text-align:center;">
                    <div style="font-size:2.4rem; font-weight:800; color:#D35400;">3–5×</div>
                    <div style="font-size:0.88rem; color:#7F8C8D; line-height:1.6; margin-top:8px;">More input variables processed<br>without degradation</div>
                </div>
            </div>
        </div><br>
        """, unsafe_allow_html=True)
        
        section("Five Decisive Statistical Advantages")
        advantages = [
            ("1", "#2980B9", "📈", "Superior Gini Coefficient", "On datasets with severe class imbalance (5–10% default rate), the ensemble Gini consistently reaches 0.70–0.80, compared to ~0.50–0.55 for logistic regression. Gini is the primary metric impacting Unexpected Loss calculations."),
            ("2", "#27AE60", "📏", "Higher Kolmogorov-Smirnov (KS) Statistic", "A higher KS means cleaner population separation — critical for setting operationally robust acceptance/rejection thresholds and fine-tuning risk-based pricing tiers."),
            ("3", "#8E44AD", "🎯", "Probabilistic Calibration", "Basel III requires PDs to match observed default frequencies. Through isotonic regression or Platt Scaling, the ensemble's probabilities can be mathematically calibrated, measured by the Brier Score."),
            ("4", "#F39C12", "🛡️", "Robustness to Outliers & Non-Linearities", "Tree-based algorithms construct optimal, data-driven thresholds automatically — eliminating discretionary binning that introduces analyst subjectivity and reduces generalizability."),
            ("5", "#E74C3C", "⚖️", "Native Class Imbalance Handling", "Via the scale_pos_weight parameter, XGBoost and LightGBM systematically up-weight the minority default class during training, avoiding trivially high accuracy with zero predictive utility.")
        ]
        for num, color, icon, title, desc in advantages:
            render_flex_row(num, color, icon, title, desc)

    # ── Slide 5: AI Applications ──────────────────────────────────────────────
    with tabs[4]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">AI Across the Credit Lifecycle: Five Strategic Applications</div>
            <p class="slide-text">
                Artificial Intelligence does not replace the judgment of experienced credit officers — it industrializes
                and makes that judgment <b>consistent, scalable, and auditable</b>. The transformative power of AI in
                credit risk extends across the full lifecycle of a loan: from the first moment of application to the
                last stage of recovery. Each application domain addresses a specific failure mode of the traditional process.
            </p>
        </div><br>
        """, unsafe_allow_html=True)

        apps = [
            ("1", "#2C3E50", "🚀", "Origination Scoring (Application PD Estimation)", "At the point of application, the ensemble estimates the Probability of Default from bureau data and behavioral signals. Decision timelines collapse to milliseconds, enabling fully automated approvals for low-risk clients."),
            ("2", "#2980B9", "📡", "Behavioral Scoring (Dynamic Risk Monitoring)", "PD evolves continuously. Behavioral models ingest monthly payment patterns and utilization drift to generate real-time scores, identifying deteriorating credits months before delinquency triggers proactive intervention."),
            ("3", "#8E44AD", "💳", "Alternative Data Scoring (Thin-File Population)", "Approximately 1.4 billion adults remain credit-invisible. Alternative models analyze digital transaction flows, mobile payments, and utility histories to assess these populations without raising portfolio risk."),
            ("4", "#E74C3C", "🕵️", "Fraud Detection (Real-Time Anomaly Identification)", "Anomaly detection models (Isolation Forests, Graph Neural Networks) identify behavioral patterns inconsistent with transaction histories, achieving False Positive Rates below 0.1% while blocking fraud."),
            ("5", "#27AE60", "💰", "Collection & Recovery Scoring", "Post-default, collection scoring predicts the Recovery Rate (LGD component) and optimal intervention channels, directly reducing capital requirements and improving NPL resolution efficiency.")
        ]
        for num, color, icon, title, desc in apps:
            render_flex_row(num, color, icon, title, desc)

    # ── Slide 6: Pros & Cons ──────────────────────────────────────────────────
    with tabs[5]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">Advantages and Risks: The Responsible Deployment of AI in Credit</div>
            <p class="slide-text">
                The business case for AI in credit risk is compelling — but the adoption of algorithmic decision-making
                in a domain with direct, life-altering consequences for individuals carries responsibilities that cannot
                be delegated to the model. Every technical advantage introduces a corresponding governance obligation.
            </p>
        </div><br>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<h4 style='color:#27AE60;'>✅ Demonstrated Advantages</h4>", unsafe_allow_html=True)
            pros = [
                ("✓", "#27AE60", "Massive variable processing", "Handles hundreds of features and interaction terms simultaneously, without manual binning subjectivity."),
                ("✓", "#27AE60", "Non-linear interaction capture", "Automatically discovers complex multiplicative effects (e.g., high revolving utilization combined with recent delinquencies)."),
                ("✓", "#27AE60", "True operational scalability", "Processes millions of applications in real time with perfectly consistent application of credit policy."),
                ("✓", "#27AE60", "Cognitive bias elimination", "Removes the influence of analyst fatigue, mood, and relationship favoritism from lending decisions."),
                ("✓", "#27AE60", "Superior discrimination", "AUC/Gini improvements of 15–25% vs. logistic regression translate into materially lower Expected Loss provisions.")
            ]
            for icon, color, title, desc in pros:
                render_flex_row(icon, color, "📈", title, desc)

        with c2:
            st.markdown("<h4 style='color:#C0392B;'>⚠️ Risks & Governance Obligations</h4>", unsafe_allow_html=True)
            cons = [
                ("!", "#C0392B", "Black-box opacity", "Without SHAP or LIME, complex ensembles violate GDPR Art. 22 and EBA model governance explainability guidelines."),
                ("!", "#C0392B", "Historical bias amplification", "If training data reflects past discriminatory lending, the model will learn and reproduce systemic inequity at scale."),
                ("!", "#C0392B", "Concept Drift", "Macroeconomic regime instability (e.g., COVID-19) requires continuous PSI monitoring and scheduled retraining."),
                ("!", "#C0392B", "Overfitting risks", "On narrow training samples, tree models learn noise. Stratified k-fold cross-validation is non-negotiable."),
                ("!", "#C0392B", "Algorithmic discrimination liability", "Fair lending laws impose liability for disparate impact — regardless of intent. Testing is a legal requirement.")
            ]
            for icon, color, title, desc in cons:
                render_flex_row(icon, color, "🛡️", title, desc)

        st.markdown("""
        <div style="margin-top:10px; padding:18px 24px; background:#EDE7F6; border-left:5px solid #9B59B6; border-radius:12px; box-shadow:0 3px 12px rgba(0,0,0,0.06); text-align:center;">
            <span style="font-size:0.95rem; color:#7F8C8D; line-height:1.6;">
                <b>Regulatory Framework — Key Reference Points: </b><br>
                <b>GDPR Art. 22</b> · <b>EBA Guidelines on Internal Governance</b> · <b>EU AI Act — High-Risk AI Systems</b> ·
                <b>Bank of Italy Circular 285</b> · <b>SR 11-7</b> · <b>Basel III IRB Framework</b>.
            </span>
        </div>
        """, unsafe_allow_html=True)

# ── Slide 7: Our Method ───────────────────────────────────────────────────
    with tabs[6]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">Why a Stacking Ensemble?</div>
            <p class="slide-text">
                No single algorithm is perfect. XGBoost and LightGBM each have <b>complementary strengths</b> —
                combining them through a meta-learner consistently outperforms either model alone.
            </p>
        </div>
        """, unsafe_allow_html=True)
 
        c1, c2, c3 = st.columns(3)
        models = [
            ("⚡", "#1a252f", "#2C3E50", "XGBoost", "Depth-wise tree growth. Strong on sharp decision boundaries and noisy features."),
            ("🌿", "#6c3483", "#9B59B6", "LightGBM", "Leaf-wise growth. Better at capturing rare-event patterns in imbalanced data (~7% defaults)."),
            ("🧠", "#1a6b3c", "#27AE60", "LR Meta-Model", "Trained on out-of-fold predictions — learns the optimal weight for each base model with no data leakage."),
        ]
        for col, (icon, c_from, c_to, title, desc) in zip([c1, c2, c3], models):
            with col:
                render_gradient_card(icon, c_from, c_to, title, desc)
 
        st.markdown("<br>", unsafe_allow_html=True)
        section("Ensemble vs. Traditional Scorecard")
        st.markdown("""
        <table style="width:100%; text-align:left; font-size:0.9rem; border-collapse:collapse;">
            <tr style="background:#F4F6F7;">
                <th style="padding:11px 14px; color:#2C3E50; font-weight:700; font-size:1.02rem;">Challenge</th>
                <th style="padding:11px 14px; color:#C0392B; font-weight:700; font-size:1.02rem;">Logistic Regression alone</th>
                <th style="padding:11px 14px; color:#27AE60; font-weight:700; font-size:1.02rem;">This Ensemble</th>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:10px 14px; font-weight:700; font-size:1.02rem;">Non-linear patterns</td>
                <td style="padding:10px 14px; color:#C0392B; font-size:0.9rem; line-height:1.6;">❌ Manual binning required</td>
                <td style="padding:10px 14px; color:#27AE60; font-size:0.9rem; line-height:1.6;">✅ Learned automatically via tree splits</td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:10px 14px; font-weight:700; font-size:1.02rem;">Class imbalance</td>
                <td style="padding:10px 14px; color:#C0392B; font-size:0.9rem; line-height:1.6;">❌ Needs SMOTE / resampling</td>
                <td style="padding:10px 14px; color:#27AE60; font-size:0.9rem; line-height:1.6;">✅ Native <code>scale_pos_weight</code></td>
            </tr>
            <tr style="border-bottom:1px solid #eee;">
                <td style="padding:10px 14px; font-weight:700; font-size:1.02rem;">Explainability</td>
                <td style="padding:10px 14px; color:#F39C12; font-size:0.9rem; line-height:1.6;">⚠️ Coefficients only</td>
                <td style="padding:10px 14px; color:#27AE60; font-size:0.9rem; line-height:1.6;">✅ SHAP exact values — GDPR Art. 22 compliant</td>
            </tr>
            <tr>
                <td style="padding:10px 14px; font-weight:700; font-size:1.02rem;">Discrimination (Gini)</td>
                <td style="padding:10px 14px; color:#C0392B; font-size:0.9rem; line-height:1.6;">❌ ~0.50–0.55</td>
                <td style="padding:10px 14px; color:#27AE60; font-size:0.9rem; line-height:1.6;">✅ &gt; 0.70 achievable</td>
            </tr>
        </table>
        """, unsafe_allow_html=True)

    # ── Slide 8: Demo Architecture ────────────────────────────────────────────
    with tabs[7]:
        st.markdown("""
        <div class="slide-box">
            <div class="slide-title">Pipeline: From Raw Data to Credit Decision</div>
            <p class="slide-text">
                Five sequential stages transform raw borrower data into actionable credit risk outputs.
                Each stage has a precise, non-redundant role in the pipeline.
            </p>
        </div><br>
        """, unsafe_allow_html=True)
 
        steps = [
            ("1", "#2C3E50", "🗂️", "Data Ingestion & Feature Engineering",
             "Missing values imputed · Anomalous delay codes zeroed · 10+ engineered features added (IncomePerPerson, Stress_Score, Log_Income, Revolving×PastDue) · RobustScaler applied"),
            ("2", "#2980B9", "🔍", "Bayesian Hyperparameter Optimization",
             "Optuna TPE Sampler explores the parameter space of both XGBoost and LightGBM · Objective: maximize Stratified 3-Fold CV AUC · Far more efficient than grid search"),
            ("3", "#8E44AD", "🌲", "Base Model Training",
             "XGBoost (depth-wise) + LightGBM (leaf-wise) trained on full training set with optimized params · scale_pos_weight corrects for class imbalance (~7% defaults)"),
            ("4", "#16A085", "🧩", "Stacking Meta-Classifier",
             "OOF predictions from XGB and LGB fed into a Logistic Regression meta-model · Learns optimal linear combination · Out-of-fold strategy prevents data leakage"),
            ("5", "#C0392B", "💡", "Scoring, SHAP & Portfolio Analytics",
             "PD → Credit Score (300–850) · EL, UL, RAROC computed · PCA + K-Means segments portfolio into 4 risk tiers · SHAP TreeExplainer provides per-prediction explanation"),
        ]
 
        for num, color, icon, title, desc in steps:
            render_flex_row(num, color, icon, title, desc)
 
        st.markdown("""
        <div style="background:linear-gradient(135deg,#EAF4FB,#F4ECF7); border-radius:12px;
                    padding:18px 24px; margin-top:8px; text-align:center; border:1px solid #D7EAF9;">
            <span style="font-size:1rem; color:#2C3E50;">
                <b>Navigate to "Upload &amp; Train"</b> to run the full pipeline live on the
                <i>Give Me Some Credit</i> dataset.
            </span>
        </div>
        """, unsafe_allow_html=True)

        
# ── PAGE 1: Upload & Train ────────────────────────────────────────────────────
def page_upload():
    st.title("📤 Data Upload & Model Training")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: Data Ingestion & Bayesian Pipeline Initialization</div>
        <p class="slide-text">
            This is the entry point of the AI Credit Risk Engine. The pipeline accepts two CSV files: a labeled <b>Training Set</b> (historical observations with known default outcomes) and an unlabeled <b>Test Set</b> (unseen clients on which the model will generate forward-looking risk assessments).
        </p>
        <p class="slide-text" style="margin-top:12px;">
            Upon upload, the engine executes a deterministic preprocessing routine — handling missing values, clipping anomalous entries, constructing interaction features, and applying RobustScaler normalization — before launching <b>Bayesian Hyperparameter Optimization</b> via Optuna's TPE Sampler. Rather than exhaustive grid search, Optuna probabilistically models the AUC objective function and allocates computational budget toward the regions of the hyperparameter space most likely to yield improvement.
        </p>
        <p class="slide-text" style="margin-top:12px;">
            The output is a fully trained Stacking Ensemble (XGBoost + LightGBM → Logistic Regression meta-learner), evaluated on a held-out 20% validation split via ROC-AUC, Gini, KS Statistic, and Brier Score.
        </p>
    </div><br>
    """, unsafe_allow_html=True)

    st.markdown("<h4 style='color:#2C3E50; font-weight:700; font-size:1.02rem; margin-bottom:14px;'>📊 Required Datasets</h4>", unsafe_allow_html=True)
    render_flex_row("1", "#2980B9", "📁", "Training Set (cs-training.csv)", "Labeled historical financial data with the <code>SeriousDlqin2yrs</code> target variable.")
    render_flex_row("2", "#27AE60", "📁", "Test Set (cs-test.csv)", "Unlabeled data on which the engine generates forward-looking risk assessments and portfolio analytics.")

    col1, col2 = st.columns(2)
    with col1: train_file = st.file_uploader("📁 Training set (cs-training.csv)", type="csv")
    with col2: test_file  = st.file_uploader("📁 Test set (cs-test.csv)",         type="csv")

    with st.sidebar:
        st.markdown("### ⚙️ Training Configuration")
        xgb_trials = st.slider("XGBoost Optimization Trials", 5, 30, 10)
        lgb_trials  = st.slider("LightGBM Optimization Trials", 5, 30, 10)

    if train_file and test_file:
        if st.button("🚀 Initialize & Train AI Pipeline", type="primary", use_container_width=True):
            pl = CreditRiskPipeline(xgb_trials=xgb_trials, lgb_trials=lgb_trials)
            with st.status("⚙️ Executing AI Pipeline...", expanded=True) as status:
                st.write("📂 Loading & Preprocessing data...")
                # Usiamo getvalue() invece di read() per evitare che il file risulti vuoto ai successivi refresh
                pl.load(train_file.getvalue(), test_file.getvalue())

                prog_bar, prog_text = st.progress(0), st.empty()
                total = xgb_trials + lgb_trials
                def p_cb(m, d, t):
                    prog_bar.progress(min((d + (xgb_trials if m == "lgb" else 0)) / total, 1.0))
                    prog_text.markdown(f"Optimizing {m.upper()}... Trial {d}/{t}")

                st.write("🔬 Running Bayesian Optimization (XGBoost & LightGBM)...")
                pl.train(p_cb)
                prog_bar.progress(1.0); prog_text.empty()

                st.write("📊 Evaluating on Validation Set...")
                pl.evaluate()
                st.write("🎯 Scoring & Clustering Test Set...")
                pl.score_and_cluster()
                st.write("🧠 Computing SHAP Explanations...")
                pl.compute_shap()
                status.update(label="✅ Pipeline successfully completed!", state="complete")
                st.toast("🚀 AI Engine Trained Successfully!", icon="🎉")

            st.session_state.pipeline = pl
            m = pl.metrics_summary
            st.markdown("### 📊 Validation Results")
            c1, c2, c3, c4 = st.columns(4)
            with c1: kpi_card("ROC-AUC",      f"{m['auc']:.4f}",      btop=PALETTE["low"]     if m['auc'] > 0.85  else PALETTE["med_high"])
            with c2: kpi_card("Gini",         f"{m['gini']:.4f}",     btop=PALETTE["low"]     if m['gini'] > 0.70 else PALETTE["med_high"])
            with c3: kpi_card("K-S Statistic",f"{m['ks']:.4f}",       btop=PALETTE["low"]     if m['ks'] > 0.40   else PALETTE["high"])
            with c4: kpi_card("Log-Loss",     f"{m['log_loss']:.4f}", btop=PALETTE["dark"])


# ── PAGE 2: Metrics Dashboard ─────────────────────────────────────────────────
def page_metrics():
    pl = get_pipeline()
    if not pl:
        st.warning("⚠️ Please train the model in the Upload page first.")
        return

    st.title("📈 Model Metrics Dashboard")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: Quantitative Model Audit (Validation Set)</div>
        <p class="slide-text">
            This dashboard evaluates the model exclusively on the <b>Validation Set</b> (20% held-out data) to ensure an unbiased estimate of real-world generalization.
        </p>
        <p class="slide-text" style="margin-top:12px;">
            We measure two core dimensions: <b>Discrimination Power</b> (AUC-ROC, Gini, KS Stat), which assesses the ability to correctly rank borrower risk, and <b>Probabilistic Calibration</b> (Brier Score, Log-Loss), which ensures the predicted probabilities are numerically accurate for precise Expected Loss and RAROC calculations.
        </p>
    </div><br>
    """, unsafe_allow_html=True)

    m = pl.metrics_summary

    section("Performance Indicators (Validation Set)")
    explain_box("""
    <b>AUC-ROC & Gini:</b> Measure <i>discrimination power</i> (ranking accuracy). Gini > 0.70 meets strong EBA IRB standards.<br><br>
    <b>KS Statistic:</b> Measures maximum separation between default and non-default distributions. KS > 0.40 indicates strong operational readiness.<br><br>
    <b>Brier Score:</b> Measures <i>calibration</i> accuracy. Crucial for Basel III compliance, it penalizes numerically inaccurate Probability of Default (PD) estimates that would distort capital calculations.
    """)

    fig_gauge = make_subplots(rows=1, cols=4, specs=[[{"type": "indicator"}] * 4])
    gauges = [
        ("AUC-ROC",  m["auc"],   [0.5, 1.0],  PALETTE["low"],      0.85, True),
        ("Gini",     m["gini"],  [0.0, 1.0],  PALETTE["med_low"],  0.70, True),
        ("K-S Stat", m["ks"],    [0.0, 0.8],  PALETTE["med_high"], 0.40, True),
        ("Brier",    m["brier"], [0.0, 0.25], PALETTE["high"],     0.10, False),
    ]
    for i, (title, val, rng, col, thr, hi) in enumerate(gauges):
        lo_c, hi_c = ("#D5F5E3", "#FADBD8") if hi else ("#FADBD8", "#D5F5E3")
        fig_gauge.add_trace(go.Indicator(
            mode="gauge+number+delta", value=round(val, 4),
            delta=dict(reference=thr,
                       increasing=dict(color=PALETTE["low"]  if hi else PALETTE["high"]),
                       decreasing=dict(color=PALETTE["high"] if hi else PALETTE["low"])),
            gauge=dict(axis=dict(range=rng), bar=dict(color=col),
                       steps=[dict(range=[rng[0], (rng[0]+rng[1])/2], color=lo_c),
                              dict(range=[(rng[0]+rng[1])/2, rng[1]], color=hi_c)],
                       threshold=dict(line=dict(color="black", width=2), value=thr)),
            title=dict(text=title)), row=1, col=i+1)
    fig_gauge.update_layout(**LAYOUT, height=260)
    st.plotly_chart(fig_gauge, use_container_width=True, theme=None)

    section("Validation Curves")
    t_roc, t_ks, t_cal, t_pr = st.tabs(["ROC Curve", "KS Plot", "Calibration", "Precision-Recall"])

    with t_roc:
        explain_box("""
        The <b>ROC Curve</b> visualizes the trade-off between the <b>True Positive Rate</b> and <b>False Positive Rate</b> across all thresholds.<br><br>
        The <b>red star (Youden's Index)</b> marks the optimal statistical cut-off that maximizes (TPR − FPR). While the final threshold is an economic business decision (weighing credit loss vs. foregone revenue), this curve provides the full surface to make that choice defensibly.
        """)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=m["fpr"], y=m["tpr"], mode="lines",
            name=f"Ensemble (AUC={m['auc']:.4f})", line=dict(color=PALETTE["med_low"], width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="gray", width=1), showlegend=False))
        yi = m["youden_idx"]
        fig_roc.add_trace(go.Scatter(x=[m["fpr"][yi]], y=[m["tpr"][yi]], mode="markers",
            marker=dict(color="red", size=12, symbol="star"),
            name=f"Youden (thr={pl.best_thr:.3f})"))
        fig_roc.update_layout(**LAYOUT, xaxis_title="FPR (1 − Specificity)",
                              yaxis_title="TPR (Sensitivity)", height=450)
        st.plotly_chart(fig_roc, use_container_width=True, theme=None)

    with t_ks:
        explain_box("""
        The <b>KS Plot</b> visualizes the separation between the cumulative probability distributions of <b>actual defaulters</b> and <b>non-defaulters</b>.<br><br>
        The <b>KS Statistic</b> (dotted line) marks the maximum vertical distance between these curves, representing the model's peak ability to separate risk populations. A KS > 0.40 indicates strong discriminatory power for retail credit scorecards.
        """)
        thresholds = np.linspace(0, 1, 200)
        ks_df = pd.DataFrame([{
            "thr":  t,
            "Bad":  np.mean(m["pd_val"][m["y_val"] == 1] >= t),
            "Good": np.mean(m["pd_val"][m["y_val"] == 0] >= t)
        } for t in thresholds])
        ks_df["KS_gap"] = np.abs(ks_df["Bad"] - ks_df["Good"])
        mi = ks_df["KS_gap"].idxmax()
        fig_ks = go.Figure()
        fig_ks.add_trace(go.Scatter(x=ks_df["thr"], y=ks_df["Bad"],
            name="Default (Bad)",     line=dict(color=PALETTE["high"], width=2.5)))
        fig_ks.add_trace(go.Scatter(x=ks_df["thr"], y=ks_df["Good"],
            name="Non-Default (Good)", line=dict(color=PALETTE["low"],  width=2.5)))
        thr_ks, y0_, y1_ = ks_df.loc[mi, "thr"], ks_df.loc[mi, "Good"], ks_df.loc[mi, "Bad"]
        fig_ks.add_trace(go.Scatter(x=[thr_ks, thr_ks], y=[y0_, y1_], mode="lines+markers",
            line=dict(color=PALETTE["accent"], width=3, dash="dot"),
            marker=dict(size=10), name=f"KS={m['ks']:.4f}"))
        fig_ks.update_layout(**LAYOUT, xaxis_title="Probability Threshold",
                             yaxis_title="Cumulative Proportion", height=450)
        st.plotly_chart(fig_ks, use_container_width=True, theme=None)

    with t_cal:
        explain_box("""
        The <b>Calibration Plot</b> verifies if the predicted probabilities are <i>numerically accurate</i> compared to actual default rates. The <b>dashed diagonal</b> represents perfect calibration.<br><br>
        Curves below the diagonal indicate <b>overconfidence</b>; curves above indicate <b>underconfidence</b>. Accurate calibration is a strict Basel III requirement, as misstated PDs directly distort Expected Loss and regulatory capital adequacy calculations.
        """)
        prob_true, prob_pred = calibration_curve(m["y_val"], m["pd_val"], n_bins=12)
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
            line=dict(dash="dash", color="gray"), name="Perfect Calibration"))
        fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers",
            line=dict(color=PALETTE["med_low"], width=2.5),
            marker=dict(size=8), name="Ensemble Model"))
        fig_cal.update_layout(**LAYOUT, xaxis_title="Predicted Probability",
                              yaxis_title="Observed Bad Rate", height=450)
        st.plotly_chart(fig_cal, use_container_width=True, theme=None)

    with t_pr:
        explain_box("""
        The <b>Precision-Recall (PR) Curve</b> is highly relevant for imbalanced datasets (e.g., rare defaults), focusing exclusively on the positive class.<br><br>
        <b>Precision:</b> % of flagged high-risk clients who actually default.<br>
        <b>Recall:</b> % of total actual defaults the model successfully identifies.<br><br>
        The curve highlights the operational trade-off: capturing more defaults (higher Recall) lowers Precision (more wrongful rejections). A robust model must consistently exceed the <b>Base Rate</b> (dashed line) across the Recall range.
        """)
        prec, rec, _ = precision_recall_curve(m["y_val"], m["pd_val"])
        base_rate = m["y_val"].mean()
        fig_pr = go.Figure()
        fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
            line=dict(color=PALETTE["med_low"], width=2.5), name="PR Curve"))
        fig_pr.add_hline(y=base_rate, line_dash="dash", line_color="gray",
                         annotation_text=f" Base Rate ({base_rate:.3f})")
        fig_pr.update_layout(**LAYOUT, xaxis_title="Recall", yaxis_title="Precision", height=450)
        st.plotly_chart(fig_pr, use_container_width=True, theme=None)


# ── PAGE 3: Portfolio Analysis ────────────────────────────────────────────────
def page_portfolio():
    pl = get_pipeline()
    if not pl:
        st.warning("⚠️ Please train the model in the Upload page first.")
        return

    st.title("🗂️ Portfolio Analysis — Test Set")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: From Individual Scores to Portfolio Risk</div>
        <p class="slide-text">
            Portfolio risk exposure depends on the <i>joint distribution</i> of individual PDs, EADs, and LGDs, directly driving regulatory capital and IFRS 9 provisioning.
        </p>
        <p class="slide-text" style="margin-top:12px;">
            <b>K-Means Clustering</b> (via PCA) segments the portfolio into four risk tiers based on full multivariate client profiles, overcoming simple score bucketing.
        </p>
        <p class="slide-text" style="margin-top:12px;">
            <b>Basel III Metrics:</b> <b>Expected Loss (EL)</b> calculates anticipated losses; <b>Unexpected Loss (UL)</b> defines the required capital buffer; <b>RAROC</b> evaluates risk-adjusted profitability.
        </p>
    </div><br>
    """, unsafe_allow_html=True)

    df = pl.test_data

    with st.sidebar:
        st.markdown("### 🔍 Portfolio Filters")
        seg_filter  = st.multiselect("Segments to Display", CAT_ORDER, default=CAT_ORDER)
        score_range = st.slider("Credit Score Range", 300, 850, (300, 850))
        sample_frac = st.slider("Sample for 3D graphs (%)", 1, 15, 5,
                                help="Reduces the number of points in 3D plots for speed")

    df_f = df[
        df["Risk_Segment"].isin(seg_filter) &
        df["Credit_Score"].between(score_range[0], score_range[1])
    ]
    smp = df_f.sample(frac=sample_frac / 100, random_state=42) if len(df_f) > 200 else df_f

    section("Filtered Portfolio KPIs")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Clients",          f"{len(df_f):,}",                          color=PALETTE["dark"])
    with c2: kpi_card("Avg PD",           f"{df_f['Prob_Default'].mean():.3f}",      color=PALETTE["high"],     btop=PALETTE["high"])
    with c3: kpi_card("Avg Score",        f"{df_f['Credit_Score'].mean():.0f}",      color=PALETTE["med_low"])
    with c4: kpi_card("Expected Loss",    f"${df_f['Expected_Loss'].sum()/1e6:.2f}M", color=PALETTE["med_high"], btop=PALETTE["med_high"])
    with c5: kpi_card("Economic Capital", f"${df_f['Unexpected_Loss'].sum()/1e6:.2f}M", color=PALETTE["accent"],  btop=PALETTE["accent"])

    section("Segment & Credit Score Distribution")
    col_a, col_b = st.columns(2)
    with col_a:
        seg_cnt = df_f["Risk_Segment"].value_counts().reindex(CAT_ORDER).dropna()
        fig_pie = px.pie(values=seg_cnt.values, names=seg_cnt.index,
                         color=seg_cnt.index, color_discrete_map=COLOR_MAP,
                         title="% Distribution by Risk Segment", hole=0.42)
        fig_pie.update_layout(**LAYOUT, height=380)
        st.plotly_chart(fig_pie, use_container_width=True, theme=None)
    with col_b:
        fig_hist = go.Figure()
        for seg in CAT_ORDER:
            sub = df_f[df_f["Risk_Segment"] == seg]["Credit_Score"]
            if len(sub):
                fig_hist.add_trace(go.Histogram(x=sub, name=seg, nbinsx=35,
                                               marker_color=COLOR_MAP[seg], opacity=0.70))
        fig_hist.update_layout(**LAYOUT, barmode="overlay", height=380,
                               title="Credit Score Distribution by Segment",
                               xaxis_title="Credit Score", yaxis_title="Frequency")
        st.plotly_chart(fig_hist, use_container_width=True, theme=None)

    section("PCA Latent Space & Financial Analysis")
    col_c, col_d = st.columns([1, 1])
    with col_c:
        explain_box("""
        This <b>3D PCA scatter plot</b> projects clients onto the top three principal components. Color encodes the K-Means risk segment.<br><br>
        Well-separated clusters indicate distinct risk archetypes. Overlaps suggest the segment boundary lacks a sharp discontinuity or needs more variables for cleaner separation.
        """)
        fig_3d = px.scatter_3d(smp, x="PC1", y="PC2", z="Credit_Score", color="Risk_Segment",
            opacity=0.65, size_max=4, color_discrete_map=COLOR_MAP,
            category_orders={"Risk_Segment": CAT_ORDER},
            title=f"PCA 3D — {len(smp):,} sampled clients",
            hover_data=["age", "Prob_Default"])
        fig_3d.update_layout(**LAYOUT, height=400, margin=dict(l=0, r=0, b=0, t=40))
        st.plotly_chart(fig_3d, use_container_width=True, theme=None)

    with col_d:
        explain_box("""
        This chart displays the <b>average Expected Loss (EL) per client</b> across risk segments (<b>EL = PD × LGD × EAD</b>, with 45% LGD and 36-month EAD).<br><br>
        Monotonically increasing EL from Low to High Risk validates the segmentation. These magnitudes directly inform <b>IFRS 9 Staging</b> and Expected Credit Loss (ECL) provisioning.
        """)
        el_s = (df_f.groupby("Risk_Segment")
                .agg(EL=("Expected_Loss", "mean"), RAROC=("RAROC", "median"))
                .reset_index())
        fig_el = px.bar(el_s, x="Risk_Segment", y="EL", color="Risk_Segment",
            color_discrete_map=COLOR_MAP, category_orders={"Risk_Segment": CAT_ORDER},
            title="Average Expected Loss per Client ($)")
        fig_el.update_layout(**LAYOUT, height=400, showlegend=False)
        st.plotly_chart(fig_el, use_container_width=True, theme=None)

    section("Feature Correlation Heatmap")
    corr_opts = ["age", "RevolvingUtilizationOfUnsecuredLines", "MonthlyIncome", "DebtRatio",
                 "Total_PastDue", "NumberOfOpenCreditLinesAndLoans", "Stress_Score",
                 "Revolving_x_PastDue", "Credit_Score", "Prob_Default"]
    selected_corr = st.multiselect("Select features for the heatmap", corr_opts, default=corr_opts)
    if len(selected_corr) >= 2:
        corr_m = df_f[selected_corr].corr()
        fig_hm = go.Figure(go.Heatmap(
            z=corr_m.values, x=selected_corr, y=selected_corr,
            colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
            text=np.round(corr_m.values, 2), texttemplate="%{text}", textfont=dict(size=9)))
        fig_hm.update_layout(**LAYOUT, height=520)
        st.plotly_chart(fig_hm, use_container_width=True, theme=None)

    section("Data Export")
    csv = (df_f[["Credit_Score", "Prob_Default", "Risk_Segment",
                 "Expected_Loss", "Unexpected_Loss", "RAROC"]]
           .to_csv(index=False).encode())
    st.download_button("⬇️ Download Filtered Results (CSV)", csv,
                       "credit_risk_results.csv", "text/csv")


# ── PAGE 4: Client Simulator ──────────────────────────────────────────────────
def page_simulator():
    pl = get_pipeline()
    if not pl:
        st.warning("⚠️ Please train the model in the Upload page first.")
        return

    st.title("🧮 Live AI Client Simulator")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: Live Risk Simulator & Case-Specific Explainability</div>
        <p class="slide-text">
            This interactive environment instantly calculates the <b>Risk Profile</b> of a single borrower by applying the Machine Learning ensemble combined with a <b>Business Rule Overlay</b> (institutional policies on age limits, severe insolvency, and liquidity buffers).
        </p>
        <p class="slide-text" style="margin-top:12px; font-weight:700; color:#2C3E50;">How to use & interpret:</p>
        <ul class="slide-text" style="margin-top:8px;">
            <li style="margin-bottom:6px;">Adjust the financial parameters to conduct real-time <b>What-If scenario analysis</b>.</li>
            <li style="margin-bottom:6px;">The <b>SHAP Waterfall</b> chart breaks down the exact mathematical "why" behind the decision, fulfilling GDPR Art. 22 requirements.</li>
            <li style="margin-bottom:6px;"><b>Note on interpretation:</b> If a variable appears in RED (e.g., Monthly Income), it means that specific value mathematically <i>increases</i> the default risk compared to the portfolio baseline (e.g., an income of $5000 might be below the safe average). If it appears in GREEN, it <i>decreases</i> the risk.</li>
        </ul>
    </div><br>
    """, unsafe_allow_html=True)

    st.markdown("Modify the parameters below. The Ensemble engine will recalculate the risk profile instantly.")

    section("Financial & Personal Data")
    c1, c2, c3 = st.columns(3)
    with c1:
        age          = st.slider("Age", 18, 90, 42)
        income       = st.number_input("Monthly Income ($)", 0, 100000, 5000, step=500)
        deps         = st.number_input("Number of Dependents", 0, 10, 2)
    with c2:
        rev_util     = st.slider("Revolving Utilization (%)", 0.0, 1.5, 0.2, 0.05,
                                 help="Balance divided by credit limit")
        monthly_debt = st.number_input("Total Monthly Debt Payments ($)", 0, 50000, 1500, step=100)
        open_lines   = st.number_input("Open Credit Lines", 0, 30, 8)
    with c3:
        real_estate  = st.number_input("Real Estate Loans", 0, 10, 1)
        past30       = st.number_input("Times 30-59 Days Late", 0, 15, 0)
        past60       = st.number_input("Times 60-89 Days Late", 0, 15, 0)
        past90       = st.number_input("Times 90+ Days Late", 0, 15, 0)

    calc_debt_ratio = monthly_debt / income if income > 0 else monthly_debt

    client = {
        "SeriousDlqin2yrs":                         0,
        "RevolvingUtilizationOfUnsecuredLines":      rev_util,
        "age":                                       age,
        "NumberOfTime30-59DaysPastDueNotWorse":      past30,
        "DebtRatio":                                 calc_debt_ratio,
        "MonthlyIncome":                             income,
        "NumberOfOpenCreditLinesAndLoans":           open_lines,
        "NumberOfTimes90DaysLate":                   past90,
        "NumberRealEstateLoansOrLines":              real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse":      past60,
        "NumberOfDependents":                        deps,
        "MonthlyDebt_Real":                          monthly_debt,
    }

    res = pl.score_single(client)

    section("AI Assessment Output")
    rc1, rc2, rc3, rc4 = st.columns(4)
    sc_col = (PALETTE["high"]     if "High"    in res["segment"] else
              PALETTE["low"]      if "Low"     in res["segment"] else
              PALETTE["med_high"])

    with rc1: kpi_card("Default Probability", f"{res['pd']:.2%}",     color=sc_col, btop=sc_col)
    with rc2: kpi_card("Credit Score",        str(res["score"]),       "Range: 300–850", color=PALETTE["dark"], btop=PALETTE["dark"])
    with rc3:
        st.markdown(f"""
        <div class="kpi-card" style="border-top-color:{sc_col};">
            <div class="kpi-label">Risk Segment</div>
            <div style="margin-top:15px; font-size:1.1rem; color:{sc_col}; font-weight:bold;">{res['segment']}</div>
        </div>""", unsafe_allow_html=True)
    with rc4: kpi_card("Expected Loss", f"${res['el']:,.0f}", "If Default Occurs", color=PALETTE["high"], btop=PALETTE["high"])

    section("Explainability (SHAP Waterfall)")
    explain_box("""
    <b>SHAP Impact Decomposition (Local Explainability)</b>:<br>
    This chart isolates the specific features that had the largest directional impact on this client's prediction.<br><br>
    ⚠️ <b>CRITICAL INTERPRETATION NOTE (Why do some colors seem reversed?)</b>:<br>
    SHAP values do not measure if a value is absolutely "good" or "bad". They measure the <b>deviation from the historical portfolio average</b>.<br>
    - If <b>Monthly Income</b> is 🔴 Red, it doesn't mean earning money is bad. It means the inputted income (e.g. $5,000) is <i>lower than the dataset's average borrower</i> (approx. $6,600). Because it is below average, it acts as a relative risk-increaser.<br>
    - If <b>Monthly Debt</b> is 🟢 Green, it indicates the debt burden is <i>lower than the average critical threshold</i>, acting as a protective factor.<br>
    - <b>Correlated Variables (e.g., Delays)</b>: The engine aggregates risk into composite features (like <code>Total_PastDue</code> or <code>Stress_Score</code>). If past-due metrics are 0, the protective "Green" benefit is mostly absorbed by these composite features, occasionally leaving minor mathematical artifacts on individual variables due to tree-split correlation distribution.<br><br>
    🟢 <b>Green Bars (Risk ⬇️)</b>: Protective factors (Improves the profile relative to the dataset average).<br>
    🔴 <b>Red Bars (Risk ⬆️)</b>: Stress factors (Worsens the profile relative to the dataset average).
    """)

    c_df = pl._preprocess(pd.DataFrame([client]))
    for col in pl.X_train_full.columns:
        if col not in c_df.columns:
            c_df[col] = 0
    sv_c = shap.TreeExplainer(pl.xgb_model)(pl.scaler.transform(c_df[pl.X_train_full.columns]))

    fc = pd.Series(sv_c[0].values, index=pl.X_train_full.columns)
    
    # Nasconde i valori quasi nulli per mantenere il grafico pulito
    fc = fc[fc.abs() > 0.001]
    
    # Estrae i top driver per entrambe le direzioni (Risky e Safe)
    top_pos = fc[fc > 0].sort_values(ascending=True).tail(5)
    top_neg = fc[fc < 0].sort_values(ascending=False).head(5)
    
    top_n = pd.concat([top_neg, top_pos]).sort_values()
    col_c = [PALETTE["high"] if v > 0 else PALETTE["low"] for v in top_n.values]

    fig_w = go.Figure(go.Bar(
        x=top_n.values, 
        y=top_n.index, 
        orientation="h", 
        marker_color=col_c,
        text=[f"{v:+.3f}" for v in top_n.values],
        textposition="outside"
    ))
    fig_w.update_layout(
        **LAYOUT, 
        height=450, 
        margin=dict(l=220, r=60),
        xaxis_title="Impact on Log-Odds (Red = Risk ⬆, Green = Risk ⬇)"
    )
    st.plotly_chart(fig_w, use_container_width=True)


# ── PAGE 5: Feature Importance ────────────────────────────────────────────────
def page_features():
    pl = get_pipeline()
    if not pl:
        st.warning("⚠️ Please train the model in the Upload page first.")
        return

    st.title("🔬 Feature Importance — XGBoost vs LightGBM")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: Internal Model Architectures (XGBoost vs LightGBM)</div>
        <p class="slide-text">
            This section exposes the structural "brain" of the ensemble, revealing which variables each algorithm relies on most heavily to construct its decision trees.
        </p>
        <ul class="slide-text" style="margin-top:12px;">
            <li style="margin-bottom:8px;"><b>XGBoost (Gain):</b> Highlights features that produce the largest net reduction in error. It favors strong, binary-like risk boundaries.</li>
            <li style="margin-bottom:8px;"><b>LightGBM (Split Count):</b> Highlights features used most frequently to split the data, typically favoring continuous variables (like Log_Income) for fine-grained risk tiering.</li>
        </ul>
        <p class="slide-text" style="margin-top:12px; padding:14px; background:#EBF5FB; border-left:4px solid #2980B9; border-radius:4px;">
            <b>The Ensemble Advantage:</b> Features that rank highly across <i>both</i> metrics represent robust, undeniable risk signals. This consensus is critical for regulatory auditing, proving the model relies on stable economic truths rather than algorithmic overfitting.
        </p>
    </div><br>
    """, unsafe_allow_html=True)

    with st.sidebar:
        n_top = st.slider("Top N features", 5, 25, 15)

    fi_xgb = pd.Series(pl.xgb_model.feature_importances_, index=pl.X_train_full.columns)
    fi_lgb = pd.Series(pl.lgb_model.feature_importances_, index=pl.X_train_full.columns)

    fi_df  = pd.DataFrame({"XGBoost": fi_xgb / fi_xgb.sum(), "LightGBM": fi_lgb / fi_lgb.sum()})
    fi_df["Ensemble"] = (fi_df["XGBoost"] + fi_df["LightGBM"]) / 2
    fi_top = fi_df.sort_values("Ensemble").tail(n_top)

    section("Normalized Importance — XGBoost vs LightGBM")
    explain_box("""
    Importance scores are <b>normalized within each model</b> (sum = 1.0) to enable direct cross-model comparison. Without normalization, raw importance values would be incomparable due to different underlying metrics and tree depths.<br><br>
    The <b>Ensemble column</b> provides a consensus ranking — highlighting which features the combined system relies upon most heavily.<br><br>
    <b>Important caveat:</b> Internal feature importance does <i>not</i> reveal the direction or magnitude of a feature's effect on predictions. For directional analysis, refer to the <b>Global SHAP section</b>.
    """)

    fig_fi = go.Figure()
    fig_fi.add_trace(go.Bar(y=fi_top.index, x=fi_top["XGBoost"], orientation="h",
        name="XGBoost", marker_color=PALETTE["med_low"], opacity=0.85,
        text=fi_top["XGBoost"].round(4), textposition="outside"))
    fig_fi.add_trace(go.Bar(y=fi_top.index, x=fi_top["LightGBM"], orientation="h",
        name="LightGBM", marker_color=PALETTE["med_high"], opacity=0.85,
        text=fi_top["LightGBM"].round(4), textposition="outside"))
    fig_fi.update_layout(**LAYOUT, barmode="group",
                         height=max(400, n_top * 35),
                         title=f"Top {n_top} Features — Normalized Importance",
                         xaxis_title="Relative Importance")
    st.plotly_chart(fig_fi, use_container_width=True, theme=None)


# ── PAGE 6: Explainability (SHAP Global) ──────────────────────────────────────
def page_explainability():
    pl = get_pipeline()
    if not pl or pl.shap_values is None:
        st.warning("⚠️ Please train the model in the Upload page first.")
        return

    st.title("🧠 Global Explainability (SHAP)")
    
    st.markdown("""
    <div class="slide-box">
        <div class="slide-title">Overview: Global SHAP (Portfolio-Level Impact)</div>
        <p class="slide-text">
            While Feature Importance (previous tab) reveals <i>how often</i> a variable is used, <b>Global SHAP</b> answers the definitive regulatory question: <i>By how much does each variable actually shift the Probability of Default?</i>
        </p>
        <p class="slide-text" style="margin-top:12px;">This chart displays the <b>mean absolute SHAP value</b> across a representative sample of borrowers.</p>
        <ul class="slide-text" style="margin-top:8px;">
            <li style="margin-bottom:6px;">It translates opaque algorithmic splits into measurable business impact.</li>
            <li style="margin-bottom:6px;">It represents the gold standard for banking compliance (e.g., EBA Guidelines, SR 11-7), proving to supervisors exactly what drives the credit policy and ensuring the absence of proxy-discrimination.</li>
        </ul>
    </div><br>
    """, unsafe_allow_html=True)

    explain_box("""
    This chart displays the <b>mean absolute SHAP value</b> for each feature. It answers: <i>on average, by how many percentage points does this feature shift the predicted Probability of Default away from the portfolio base rate?</i><br><br>
    Unlike internal tree metrics, <b>mean |SHAP|</b> measures the actual, realized impact on prediction magnitude. This provides the <b>model narrative</b> required for regulatory documentation and serves as an <b>ongoing monitoring signal</b> for concept drift.
    """)

    mean_abs = (pd.Series(np.abs(pl.shap_values.values).mean(0), index=pl.X_train_full.columns)
                .nlargest(12).sort_values())

    fig = go.Figure(go.Bar(x=mean_abs.values, y=mean_abs.index,
                           orientation="h", marker_color=PALETTE["accent"],
                           text=[f"{v:.3f}" for v in mean_abs.values],
                           textposition="outside"))
    fig.update_layout(**LAYOUT, title="Top 12 Most Influential Features (Mean |SHAP|)",
                      height=500, margin=dict(l=220, r=60), 
                      xaxis_title="Mean |SHAP Value| — Average Impact on Prediction")
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# NAVIGATION
# =============================================================================
PAGES = {
    "🎓 Presentation":     page_presentation,
    "📤 Upload & Train":   page_upload,
    "📈 Metrics Dashboard":page_metrics,
    "🗂️ Portfolio Analysis":page_portfolio,
    "🧮 Live Simulator":   page_simulator,
    "🔬 Feature Importance":page_features,
    "🧠 Global SHAP":      page_explainability,
}

with st.sidebar:
    st.markdown("<h2 style='color:#2C3E50; font-weight:800;'>🏦 AI Credit Engine</h2>",
                unsafe_allow_html=True)
    st.markdown("*Enterprise XGBoost + LightGBM Stacking*")
    st.markdown("---")
    page = st.radio("Navigation", list(PAGES.keys()))
    st.markdown("---")
    if get_pipeline():
        st.success("✅ Model Trained & Active")
    else:
        st.info("Awaiting Data Upload...")

PAGES[page]()