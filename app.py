
from __future__ import annotations
import os, io, json
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
    confusion_matrix,mean_absolute_error,mean_squared_error,r2_score)
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.inspection import permutation_importance
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
from reportlab.lib.styles import getSampleStyleSheet
from src.data_utils import make_demo_data,clean_data

ROOT=os.path.dirname(os.path.abspath(__file__))
MODEL_DIR=os.path.join(ROOT,"models"); OUT=os.path.join(ROOT,"outputs")
os.makedirs(MODEL_DIR,exist_ok=True); os.makedirs(OUT,exist_ok=True)
st.set_page_config(page_title="Customer Intelligence | Analytics",page_icon="📊",layout="wide",initial_sidebar_state="expanded")

# Premium enterprise-style visual system: compact canvas + dark navigation sidebar.
st.markdown("""
<style>
:root { --ink:#17263d; --muted:#607086; --line:#dfe6ef; --canvas:#f5f7fb; --navy:#17304d; --teal:#2f7890; }
.stApp { background:linear-gradient(180deg,#f8fafd 0%,#f1f5fa 100%); color:var(--ink); }
.block-container {
    width: 100% !important;
    max-width: 100% !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.2rem !important;
    padding-right: 1.2rem !important;
    box-sizing: border-box !important;
}
/* Responsive dashboard columns */
[data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important;
    gap: 0.8rem !important;
}

[data-testid="stHorizontalBlock"] > [data-testid="column"] {
    min-width: 0 !important;
    flex: 1 1 220px !important;
}

/* Prevent dashboard cards from overflowing */
[data-testid="stMetric"] {
    width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}

[data-testid="stMetricValue"] {
    overflow-wrap: anywhere !important;
}
[data-testid="stHeader"] { background:rgba(248,250,253,.96); border-bottom:1px solid #e7edf4; }
[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e1e8f0; }
[data-testid="stSidebar"] > div:first-child { padding:.95rem .8rem 1.2rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] label { color:#34465e !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { opacity:1 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div { background:#fff; border:1px solid #d6e0eb; color:#24364b; border-radius:10px; min-height:42px; }
[data-testid="stSidebar"] [data-baseweb="select"] div, [data-testid="stSidebar"] [data-baseweb="select"] span { color:#24364b !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color:#34465e !important; }
[data-testid="stSidebar"] hr { border-color:#e4ebf3; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background:#f8fafd; border:1px solid #e1e8f0; border-radius:10px; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { color:#34465e !important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background:#fbfdff; border-color:#cbd8e6; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] small { color:#64748b !important; }
h1,h2,h3 { color:var(--ink) !important; letter-spacing:-.025em; }
h1 { font-size:1.85rem !important; font-weight:790 !important; }
h2 { font-size:1.24rem !important; font-weight:740 !important; margin-top:.7rem !important; margin-bottom:.3rem !important; }
h3 { font-size:1rem !important; font-weight:700 !important; }
p,li { color:#4b5c73; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:13px; padding:12px 15px; box-shadow:0 4px 14px rgba(20,38,65,.045); min-height:92px; }
[data-testid="stMetricLabel"] { color:#64748b !important; font-size:.72rem !important; font-weight:760 !important; letter-spacing:.035em; }
[data-testid="stMetricValue"] { color:#142b4d !important; font-size:1.45rem !important; font-weight:800 !important; }
[data-testid="stAlert"] { border-radius:10px; border:1px solid #e1e8f0; padding:.6rem .8rem; }
.stButton > button,.stDownloadButton > button,[data-testid="stFormSubmitButton"] button {
 border-radius:10px!important; min-height:2.5rem; font-weight:700!important;
 border:1px solid #cbd8e6!important; background:#fff!important; color:#263e5a!important;
 box-shadow:0 3px 8px rgba(28,52,82,.05)!important; transition:all .15s ease;
}
.stButton > button:hover,.stDownloadButton > button:hover,[data-testid="stFormSubmitButton"] button:hover {
 background:#edf4fc!important; border-color:#9ebbd8!important; color:#174b7a!important;
 transform:translateY(-1px);
}
.stButton > button:focus,.stDownloadButton > button:focus,[data-testid="stFormSubmitButton"] button:focus {
 outline:2px solid #9dbbd8!important; outline-offset:2px!important;
}
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid var(--line); border-radius:10px; overflow:hidden; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:10px; }
hr { border-color:var(--line); margin:.7rem 0; }
.hero { background:linear-gradient(112deg,#fff 0%,#edf4ff 58%,#e9f8f5 100%); border:1px solid #dce6f2; border-radius:15px; padding:17px 21px; margin:0 0 12px; box-shadow:0 5px 18px rgba(28,55,90,.05); }
.hero-row { display:flex; justify-content:space-between; align-items:center; gap:16px; }
.hero-kicker { color:#087f78; font-size:.67rem; text-transform:uppercase; letter-spacing:.14em; font-weight:850; margin-bottom:5px; }
.hero-title { color:#14233b; font-size:1.65rem; font-weight:830; letter-spacing:-.04em; line-height:1.15; }
.hero-subtitle { color:#53657b; margin-top:6px; font-size:.88rem; }
.hero-pill { white-space:nowrap; background:#e7f5f3; color:#126b65; border:1px solid #b9e2dc; border-radius:8px; padding:7px 10px; font-size:.68rem; font-weight:800; }
.section-note { color:#65758a; font-size:.81rem; margin-top:-3px; margin-bottom:8px; }
.side-brand { padding:12px 11px; border:1px solid #e0e8f1; border-radius:12px; background:linear-gradient(135deg,#ffffff,#f3f7fc); margin-bottom:9px; }
.side-logo { display:flex; align-items:center; gap:9px; color:#172b49; font-size:.96rem; font-weight:820; }
.side-mark { width:33px; height:33px; display:inline-flex; align-items:center; justify-content:center; border-radius:9px; background:linear-gradient(135deg,#315f91,#5b8db8); color:white; font-weight:900; }
.side-caption { color:#718198; font-size:.65rem; letter-spacing:.10em; font-weight:780; margin-top:7px; }
.side-section { color:#7a8ba0; font-size:.65rem; letter-spacing:.12em; font-weight:850; margin:12px 0 5px; text-transform:uppercase; }
.side-description { color:#53657b !important; font-size:.77rem; line-height:1.45; }
.side-status { background:#eaf5f1; color:#21664f; border:1px solid #c8e5d9; border-radius:8px; padding:8px 9px; font-size:.72rem; font-weight:750; margin-top:9px; }
.info-card { background:#fff; border:1px solid #dfe7f0; border-radius:12px; padding:12px 14px; min-height:108px; box-shadow:0 3px 12px rgba(20,38,65,.035); }
.info-label { color:#64748b; font-size:.68rem; font-weight:800; letter-spacing:.06em; text-transform:uppercase; }
.info-value { color:#172b49; font-size:1.2rem; font-weight:820; margin-top:5px; }
.info-copy { color:#65758a; font-size:.76rem; line-height:1.35; margin-top:3px; }
.insight-panel { background:linear-gradient(110deg,#fff,#f0f7fb); border:1px solid #dce7ef; border-radius:12px; padding:13px 15px; }
.insight-title { color:#18314d; font-size:.88rem; font-weight:800; margin-bottom:5px; }
.insight-copy { color:#53657b; font-size:.78rem; line-height:1.45; }
</style>
""", unsafe_allow_html=True)
st.sidebar.markdown("""
<div class="side-brand"><div class="side-logo"><span class="side-mark">CI</span><span>Customer Intelligence</span></div><div class="side-caption">ANALYTICS · RETENTION · REVENUE</div></div>
""", unsafe_allow_html=True)
st.sidebar.markdown('<div class="side-section">Workspace overview</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="side-description">Monitor customer health, understand retention drivers and turn predictive signals into practical business actions.</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hero"><div class="hero-row"><div><div class="hero-kicker">Customer intelligence · Retention · Revenue planning</div><div class="hero-title">Customer Retention &amp; Revenue Intelligence</div><div class="hero-subtitle">A decision-support workspace to understand customer behaviour, detect churn risk and estimate the next 90 days of revenue.</div></div><div class="hero-pill">● ANALYTICS WORKSPACE</div></div></div>
""", unsafe_allow_html=True)

@st.cache_data
def demo(): return make_demo_data()

def engineer(frame):
    x=frame.copy()
    if "tenure_months" in x:
        x["tenure_band"]=pd.cut(pd.to_numeric(x["tenure_months"],errors="coerce"),
            [-1,6,12,24,48,10000],labels=["0-6","7-12","13-24","25-48","49+"]).astype(object)
    if {"total_charges","tenure_months"}.issubset(x):
        x["avg_historical_monthly"]=pd.to_numeric(x["total_charges"],errors="coerce")/pd.to_numeric(x["tenure_months"],errors="coerce").replace(0,np.nan)
    if {"support_tickets","tenure_months"}.issubset(x):
        x["ticket_rate"]=pd.to_numeric(x["support_tickets"],errors="coerce")/pd.to_numeric(x["tenure_months"],errors="coerce").replace(0,np.nan)
    return x

def predictors(df,target):
    excluded={"customer_id","churn","revenue_next_90d","signup_date"}
    cols=[c for c in df.columns if c not in excluded and not df[c].isna().all()]
    # Do not use service_cost as a predictor; it is reserved for profitability reporting.
    cols=[c for c in cols if c!="service_cost"]
    return cols

def preprocessor(X):
    nums=X.select_dtypes(include=np.number).columns.tolist()
    cats=[c for c in X.columns if c not in nums]
    trans=[]
    if nums: trans.append(("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums))
    if cats: trans.append(("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cats))
    return ColumnTransformer(trans)

def train_churn(df):
    d=df.dropna(subset=["churn"]).copy(); y=d.churn.astype(int)
    if y.nunique()!=2 or y.value_counts().min()<3: raise ValueError("Churn target needs both classes and at least 3 rows per class.")
    cols=predictors(d,"churn"); X=engineer(d[cols])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    estimators={"Logistic Regression":LogisticRegression(max_iter=1500,class_weight="balanced"),
      "Decision Tree":DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,class_weight="balanced",random_state=42),
      "Random Forest":RandomForestClassifier(n_estimators=220,min_samples_leaf=3,class_weight="balanced",random_state=42,n_jobs=-1),
      "KNN":KNeighborsClassifier(n_neighbors=9,weights="distance")}
    results={}; fitted={}
    for name,model in estimators.items():
        pipe=Pipeline([("prep",preprocessor(Xtr)),("model",model)])
        pipe.fit(Xtr,ytr); prob=pipe.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
        results[name]={"Accuracy":accuracy_score(yte,pred),"Precision":precision_score(yte,pred,zero_division=0),
          "Recall":recall_score(yte,pred,zero_division=0),"F1":f1_score(yte,pred,zero_division=0),"ROC-AUC":roc_auc_score(yte,prob)}
        fitted[name]={"pipeline":pipe,"X_test":Xte,"y_test":yte,"prob":prob}
    best=max(results,key=lambda n:results[n]["F1"])
    return {"results":results,"fitted":fitted,"best":best,"features":cols,"trained_at":datetime.now().isoformat()}

def train_revenue(df):
    d=df.dropna(subset=["revenue_next_90d"]).copy(); y=pd.to_numeric(d.revenue_next_90d,errors="coerce")
    ok=y.notna() & np.isfinite(y); d=d.loc[ok]; y=y.loc[ok]
    if len(d)<30: raise ValueError("At least 30 valid revenue_next_90d targets are required.")
    cols=predictors(d,"revenue_next_90d"); X=engineer(d[cols])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    estimators={"Linear Regression":LinearRegression(),
      "Decision Tree Regressor":DecisionTreeRegressor(max_depth=6,min_samples_leaf=5,random_state=42),
      "Random Forest Regressor":RandomForestRegressor(n_estimators=220,min_samples_leaf=3,random_state=42,n_jobs=-1)}
    results={}; fitted={}
    for name,model in estimators.items():
        pipe=Pipeline([("prep",preprocessor(Xtr)),("model",model)])
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        results[name]={"MAE":mean_absolute_error(yte,pred),"MSE":mean_squared_error(yte,pred),
          "RMSE":mean_squared_error(yte,pred)**.5,"R2":r2_score(yte,pred)}
        fitted[name]={"pipeline":pipe,"X_test":Xte,"y_test":yte,"pred":pred}
    best=min(results,key=lambda n:results[n]["RMSE"])
    return {"results":results,"fitted":fitted,"best":best,"features":cols,"trained_at":datetime.now().isoformat()}

def save_bundle(bundle,filename):
    joblib.dump({"pipeline":bundle["fitted"][bundle["best"]]["pipeline"],"model_name":bundle["best"],
                 "features":bundle["features"],"trained_at":bundle["trained_at"]},os.path.join(MODEL_DIR,filename))

def risk_band(p,threshold=.5):
    return "High" if p>=max(threshold,.70) else ("Medium" if p>=threshold else "Low")

def add_history(records):
    path=os.path.join(OUT,"prediction_history.csv")
    new=pd.DataFrame(records)
    if os.path.exists(path): new=pd.concat([pd.read_csv(path),new],ignore_index=True)
    new.to_csv(path,index=False)

def make_pdf(lines):
    b=io.BytesIO(); doc=SimpleDocTemplate(b,pagesize=A4); styles=getSampleStyleSheet()
    story=[Paragraph("Customer Intelligence Report",styles["Title"]),Spacer(1,14)]
    for line in lines: story.extend([Paragraph(str(line),styles["BodyText"]),Spacer(1,7)])
    doc.build(story); return b.getvalue()

# Data source and compact grouped navigation
st.sidebar.markdown('<div class="side-section">Data connection</div>', unsafe_allow_html=True)
source=st.sidebar.radio("Choose dataset",["Included synthetic demo CSV","Upload customer CSV"],label_visibility="collapsed")
if source=="Upload customer CSV":
    up=st.sidebar.file_uploader("Upload customer file",type=["csv"])
    if up is None: st.info("Upload a customer CSV or select the included demo dataset."); st.stop()
    raw=pd.read_csv(up)
else:
    raw=pd.read_csv(os.path.join(ROOT,"data","raw","demo_customers.csv"))
df,clean_notes=clean_data(raw)
df=engineer(df)
st.sidebar.caption(f"●  {len(df):,} customer records loaded")
with st.sidebar.expander("Data quality log"):
    for note in clean_notes: st.write("•",note)
nav_groups={
 "01 · Overview & data":["Overview","Data Quality & EDA"],
 "02 · Machine learning":["Churn Prediction","Revenue Prediction","Model Evaluation","Customer Segmentation","Explainability & Tuning"],
 "03 · Business intelligence":["Customer Intelligence","Revenue Scenarios","Cohort & Profitability"],
 "04 · Operations & reports":["Batch Prediction","Monitoring & Model Versions","Reports & History","Feature Catalogue"]}
nav_labels=[f"{group}  /  {item}" for group,items in nav_groups.items() for item in items]
nav_lookup={f"{group}  /  {item}":item for group,items in nav_groups.items() for item in items}
previous=st.session_state.get("active_page","Overview")
current_label=next((label for label,item in nav_lookup.items() if item==previous),nav_labels[0])
st.sidebar.markdown('<div class="side-section">Explore workspace</div>', unsafe_allow_html=True)
selected_label=st.sidebar.selectbox("Navigate to a workspace",nav_labels,index=nav_labels.index(current_label),label_visibility="collapsed")
page=nav_lookup[selected_label]
st.session_state.active_page=page
st.sidebar.markdown('<div class="side-status">● DATA CONNECTED &nbsp; · &nbsp; DEMO ENVIRONMENT</div>', unsafe_allow_html=True)
st.sidebar.caption("Workspace tools · Model insights · Reporting")
if "churn_bundle" not in st.session_state: st.session_state.churn_bundle=None
if "revenue_bundle" not in st.session_state: st.session_state.revenue_bundle=None

# Universal dataset summary — compact, information-rich and driven by the selected data.
customer_count=len(df)
churn_rate=float(df["churn"].mean()) if "churn" in df and df["churn"].notna().any() else np.nan
revenue_total=float(pd.to_numeric(df["revenue_next_90d"],errors="coerce").sum()) if "revenue_next_90d" in df else np.nan
revenue_avg=float(pd.to_numeric(df["revenue_next_90d"],errors="coerce").mean()) if "revenue_next_90d" in df else np.nan
churn_count=int(df["churn"].fillna(0).astype(int).sum()) if "churn" in df else 0
retained_count=max(customer_count-churn_count,0) if "churn" in df else 0
high_risk_count=int(round(customer_count*churn_rate)) if np.isfinite(churn_rate) else None
st.markdown("### Dataset & business snapshot")
st.markdown('<div class="section-note">A live summary of customer volume, retention outcomes and the revenue represented in the selected dataset.</div>', unsafe_allow_html=True)
k1,k2,k3=st.columns(3,gap="small")
k1.metric("CUSTOMER RECORDS",f"{customer_count:,}",help="Number of customer rows currently loaded.")
k2.metric("OBSERVED CHURN RATE",f"{churn_rate:.1%}" if np.isfinite(churn_rate) else "Not supplied",help="Share of records with churn = 1.")
k3.metric("NEXT-90-DAY REVENUE",f"{revenue_total:,.0f}" if np.isfinite(revenue_total) else "Not supplied",help="Sum of the supplied next-90-day revenue target.")
k4,k5,k6=st.columns(3,gap="small")
k4.metric("RETAINED CUSTOMERS",f"{retained_count:,}" if "churn" in df else "Not supplied")
k5.metric("CHURNED CUSTOMERS",f"{churn_count:,}" if "churn" in df else "Not supplied")
k6.metric("AVG. 90-DAY REVENUE",f"{revenue_avg:,.0f}" if np.isfinite(revenue_avg) else "Not supplied")

if page=="Overview":
    st.subheader("Business performance overview")
    st.markdown('<div class="section-note">A concise view of retention outcomes, customer revenue distribution and the signals worth investigating.</div>',unsafe_allow_html=True)
    a,b=st.columns([1,1],gap="medium")
    with a:
        if "churn" in df and df["churn"].notna().any():
            counts=df["churn"].map({0:"Retained",1:"Churned"}).value_counts().reindex(["Retained","Churned"]).fillna(0)
            fig,ax=plt.subplots(figsize=(6.2,3.35)); bars=ax.bar(counts.index,counts.values,color=["#238a8d","#e08b52"],width=.55)
            ax.set_title("Customer retention mix",loc="left",fontsize=12,fontweight="bold",color="#20344d",pad=12)
            ax.set_ylabel("Customer records",color="#64748b"); ax.spines[["top","right"]].set_visible(False); ax.spines[["left","bottom"]].set_color("#d8e1eb")
            ax.grid(axis="y",alpha=.18); ax.set_axisbelow(True); ax.bar_label(bars,fmt="%.0f",padding=3,color="#334155",fontsize=9); fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        else: st.info("A churn target is needed to display retention mix.")
    with b:
        if "revenue_next_90d" in df:
            vals=pd.to_numeric(df["revenue_next_90d"],errors="coerce").dropna()
            fig,ax=plt.subplots(figsize=(6.2,3.35)); ax.hist(vals,bins=20,color="#4c83b6",edgecolor="white",alpha=.92)
            if len(vals): ax.axvline(vals.mean(),color="#0f766e",linestyle="--",linewidth=2,label=f"Mean {vals.mean():,.0f}"); ax.legend(frameon=False)
            ax.set_title("Next-90-day revenue distribution",loc="left",fontsize=12,fontweight="bold",color="#20344d",pad=12)
            ax.set_xlabel("Revenue per customer",color="#64748b"); ax.set_ylabel("Customer count",color="#64748b"); ax.spines[["top","right"]].set_visible(False); ax.spines[["left","bottom"]].set_color("#d8e1eb"); ax.grid(axis="y",alpha=.18); ax.set_axisbelow(True); fig.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)
        else: st.info("A revenue_next_90d target is needed to display the revenue distribution.")

    st.markdown("### Retention and revenue signals")
    i1,i2,i3=st.columns(3,gap="small")
    churn_label=f"{churn_count:,} customers" if "churn" in df else "Churn labels unavailable"
    retained_label=f"{retained_count:,} customers" if "churn" in df else "Churn labels unavailable"
    avg_label=f"{revenue_avg:,.0f}" if np.isfinite(revenue_avg) else "Revenue target unavailable"
    i1.markdown(f'<div class="info-card"><div class="info-label">Retention base</div><div class="info-value">{retained_label}</div><div class="info-copy">Customers marked as not churned in the current dataset.</div></div>',unsafe_allow_html=True)
    i2.markdown(f'<div class="info-card"><div class="info-label">Observed churn</div><div class="info-value">{churn_label}</div><div class="info-copy">Historical labels, not future predictions. Train the classifier to estimate risk for new customers.</div></div>',unsafe_allow_html=True)
    i3.markdown(f'<div class="info-card"><div class="info-label">Average 90-day revenue</div><div class="info-value">{avg_label}</div><div class="info-copy">Mean supplied revenue target per customer record.</div></div>',unsafe_allow_html=True)

    left,right=st.columns([1.2,1],gap="medium")
    with left:
        st.markdown("#### What this workspace helps you do")
        st.markdown("""- **Identify churn risk:** train and compare classification models to estimate customer-level churn probability.
- **Understand revenue potential:** compare regression models for next-90-day customer revenue.
- **Prioritise retention work:** rank customers by predicted risk and review rule-based retention suggestions.
- **Explain model behaviour:** inspect permutation importance and evaluate model performance on held-out data.""")
    with right:
        st.markdown("#### Data and model readiness")
        st.success(f"Dataset connected · {customer_count:,} customer records available")
        st.write(f"**Fields available:** {len(df.columns)}")
        st.write(f"**Churn model:** {'Trained in this session' if st.session_state.get('churn_bundle') else 'Not trained yet'}")
        st.write(f"**Revenue model:** {'Trained in this session' if st.session_state.get('revenue_bundle') else 'Not trained yet'}")
        st.caption("The supplied demo data is synthetic. Metrics and scenario outputs are for demonstration and should not be interpreted as validated business forecasts.")

    st.markdown('<div class="insight-panel"><div class="insight-title">How to read this dashboard</div><div class="insight-copy">Observed churn and revenue describe the labels already present in the dataset. They are not model predictions. To generate forward-looking estimates, open <b>Churn Prediction</b> or <b>Revenue Prediction</b>, train the models, and then use the customer-level prediction tools.</div></div>',unsafe_allow_html=True)

elif page=="Data Quality & EDA":
    st.subheader("Dataset quality and exploratory analysis")
    st.dataframe(df.head(100),use_container_width=True)
    quality=pd.DataFrame({"dtype":df.dtypes.astype(str),"missing":df.isna().sum(),"missing_%":(df.isna().mean()*100).round(1),"unique":df.nunique()})
    st.dataframe(quality,use_container_width=True)
    st.dataframe(df.select_dtypes(include=np.number).describe().T,use_container_width=True)
    if "churn" in df and "contract_type" in df:
        st.write("Churn rate by contract"); st.bar_chart(df.groupby("contract_type").churn.mean())
    nums=df.select_dtypes(include=np.number)
    if len(nums.columns)>1:
        fig,ax=plt.subplots(figsize=(9,5)); sns.heatmap(nums.corr(),cmap="coolwarm",center=0,ax=ax); st.pyplot(fig); plt.close(fig)

elif page=="Churn Prediction":
    st.subheader("Binary churn classification")
    if st.button("Train and compare four churn models"):
        try:
            with st.spinner("Training classification pipelines..."):
                st.session_state.churn_bundle=train_churn(df)
                save_bundle(st.session_state.churn_bundle,"churn_model.joblib")
            st.success("Models trained and best-F1 model saved.")
        except Exception as e: st.error(str(e))
    bundle=st.session_state.churn_bundle
    if bundle:
        st.dataframe(pd.DataFrame(bundle["results"]).T.style.format("{:.3f}"))
        model_name=st.selectbox("Choose classifier",list(bundle["fitted"]),index=list(bundle["fitted"]).index(bundle["best"]))
        pipe=bundle["fitted"][model_name]["pipeline"]
        st.caption("Single-customer prediction uses a representative first customer row as an editable starting point. Change values before predicting.")
        base=df.iloc[0]
        row={}
        cols=st.columns(2)
        for i,c in enumerate(bundle["features"]):
            with cols[i%2]:
                if pd.api.types.is_numeric_dtype(df[c]):
                    row[c]=st.number_input(c,value=float(pd.to_numeric(df[c],errors="coerce").median()),key="churn_"+c)
                else:
                    opts=sorted(df[c].dropna().astype(str).unique())
                    row[c]=st.selectbox(c,opts,key="churn_"+c) if len(opts) else "Unknown"
        if st.button("Predict churn"):
            prob=float(pipe.predict_proba(engineer(pd.DataFrame([row])))[0,1])
            threshold=st.slider("Decision threshold",.05,.95,.50,.05,key="churn_threshold")
            band=risk_band(prob,threshold)
            st.metric("Churn probability",f"{prob:.1%}"); st.success(f"Risk category: {band}")
            st.session_state.last_churn={"timestamp":datetime.now().isoformat(),"probability":prob,"risk":band}
            add_history([{"timestamp":datetime.now().isoformat(),"type":"single_churn","prediction":prob,"risk":band}])
    else: st.info("Train the models to enable predictions.")

elif page=="Revenue Prediction":
    st.subheader("Customer-level next-90-day revenue regression")
    if st.button("Train and compare three revenue models"):
        try:
            with st.spinner("Training regression pipelines..."):
                st.session_state.revenue_bundle=train_revenue(df)
                save_bundle(st.session_state.revenue_bundle,"revenue_model.joblib")
            st.success("Regression models trained and best-RMSE model saved.")
        except Exception as e: st.error(str(e))
    bundle=st.session_state.revenue_bundle
    if bundle:
        st.dataframe(pd.DataFrame(bundle["results"]).T.style.format("{:.3f}"))
        name=st.selectbox("Choose regressor",list(bundle["fitted"]),index=list(bundle["fitted"]).index(bundle["best"]))
        pipe=bundle["fitted"][name]["pipeline"]; row={}; cols=st.columns(2)
        for i,c in enumerate(bundle["features"]):
            with cols[i%2]:
                if pd.api.types.is_numeric_dtype(df[c]): row[c]=st.number_input(c,value=float(pd.to_numeric(df[c],errors="coerce").median()),key="rev_"+c)
                else:
                    opts=sorted(df[c].dropna().astype(str).unique()); row[c]=st.selectbox(c,opts,key="rev_"+c) if len(opts) else "Unknown"
        if st.button("Predict next-90-day revenue"):
            pred=max(0,float(pipe.predict(engineer(pd.DataFrame([row])))[0]))
            st.metric("Predicted customer revenue",f"{pred:,.2f}")
            st.session_state.last_revenue={"timestamp":datetime.now().isoformat(),"prediction":pred}
            add_history([{"timestamp":datetime.now().isoformat(),"type":"single_revenue","prediction":pred,"risk":""}])
    else: st.info("Train the regression models to enable predictions.")

elif page=="Model Evaluation":
    st.subheader("Holdout evaluation")
    if st.session_state.churn_bundle:
        cb=st.session_state.churn_bundle; st.write("Classification metrics"); st.dataframe(pd.DataFrame(cb["results"]).T)
        n=st.selectbox("Confusion matrix model",list(cb["fitted"]))
        item=cb["fitted"][n]; yhat=(item["prob"]>=.5).astype(int)
        fig,ax=plt.subplots(); sns.heatmap(confusion_matrix(item["y_test"],yhat),annot=True,fmt="d",cmap="Blues",ax=ax); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); st.pyplot(fig); plt.close(fig)
    else: st.info("Train churn models first.")
    if st.session_state.revenue_bundle:
        rb=st.session_state.revenue_bundle; st.write("Regression metrics"); st.dataframe(pd.DataFrame(rb["results"]).T)
        n=st.selectbox("Residual plot model",list(rb["fitted"]))
        item=rb["fitted"][n]; residual=item["y_test"]-item["pred"]
        fig,ax=plt.subplots(); ax.scatter(item["pred"],residual,alpha=.5); ax.axhline(0,color="red"); ax.set_xlabel("Predicted"); ax.set_ylabel("Residual"); st.pyplot(fig); plt.close(fig)
    else: st.info("Train revenue models first.")

elif page=="Customer Segmentation":
    st.subheader("K-Means customer segmentation")
    features=[c for c in ["tenure_months","monthly_charges","total_charges","support_tickets","usage_gb"] if c in df]
    if len(features)<2: st.warning("At least two numeric customer behaviour fields are required.")
    else:
        k=st.slider("Number of clusters",2,8,4)
        X=df[features].apply(pd.to_numeric,errors="coerce")
        valid=X.dropna()
        if len(valid)>=k:
            scaler=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
            Z=scaler.fit_transform(valid); km=KMeans(n_clusters=k,n_init=10,random_state=42)
            seg=df.loc[valid.index].copy(); seg["segment"]=km.fit_predict(Z)
            st.dataframe(seg.groupby("segment")[features].mean().round(2))
            fig,ax=plt.subplots(); sns.scatterplot(data=seg,x=features[0],y=features[1],hue="segment",palette="tab10",ax=ax); st.pyplot(fig); plt.close(fig)
            st.download_button("Export segments CSV",seg.to_csv(index=False).encode(),"customer_segments.csv","text/csv")
            st.session_state.segments=seg

elif page=="Explainability & Tuning":
    st.subheader("Feature importance, SHAP and hyperparameter tuning")
    choice=st.radio("Model",["Churn","Revenue"],horizontal=True)
    bundle=st.session_state.churn_bundle if choice=="Churn" else st.session_state.revenue_bundle
    if not bundle: st.info("Train the selected model first.")
    else:
        best=bundle["best"]; item=bundle["fitted"][best]; pipe=item["pipeline"]; X=item["X_test"]; y=item["y_test"]
        try:
            pi=permutation_importance(pipe,X,y,n_repeats=5,random_state=42,n_jobs=-1,
                scoring="f1" if choice=="Churn" else "neg_mean_absolute_error")
            st.write("Permutation importance (predictive association, not causation)")
            st.bar_chart(pd.Series(pi.importances_mean,index=X.columns).sort_values().tail(15))
        except Exception as e: st.warning(str(e))
        if st.button("Run RandomizedSearchCV"):
            try:
                if choice=="Churn":
                    base=Pipeline([("prep",preprocessor(X)),("model",RandomForestClassifier(class_weight="balanced",random_state=42))]); scoring="f1"
                else:
                    base=Pipeline([("prep",preprocessor(X)),("model",RandomForestRegressor(random_state=42))]); scoring="neg_mean_absolute_error"
                params={"model__n_estimators":[100,180,260],"model__max_depth":[None,5,10,15],"model__min_samples_leaf":[1,3,5]}
                search=RandomizedSearchCV(base,params,n_iter=8,cv=3,scoring=scoring,random_state=42,n_jobs=-1)
                with st.spinner("Searching parameters..."): search.fit(X,y)
                st.success(f"Best cross-validation score: {search.best_score_:.4f}"); st.json(search.best_params_)
                st.session_state.tuned_pipeline=search.best_estimator_
            except Exception as e: st.error(f"Search could not run: {e}")
        if st.button("Try SHAP explanation"):
            try:
                import shap
                st.info("SHAP is an optional dependency. For a model-agnostic explanation, KernelExplainer can be slow; use a small sample.")
                st.write("Use the permutation importance above for a fast, stable global explanation. SHAP compatibility depends on the installed model and package versions.")
                st.caption("SHAP package detected. A dedicated local explanation can be added for a selected tree model if required.")
            except Exception: st.warning("SHAP is not installed/compatible. Permutation importance is available as the explainability fallback.")

elif page=="Customer Intelligence":
    st.subheader("CLV, risk ranking and retention suggestions")
    if st.session_state.churn_bundle:
        bundle=st.session_state.churn_bundle; pipe=bundle["fitted"][bundle["best"]]["pipeline"]
        X=engineer(df[bundle["features"]]); probs=pipe.predict_proba(X)[:,1]
        risk=df[["customer_id"]].copy(); risk["churn_probability"]=probs
        risk["risk_band"]=pd.cut(probs,[-.001,.3,.6,1],labels=["Low","Medium","High"])
        st.dataframe(risk.sort_values("churn_probability",ascending=False).head(50))
        st.download_button("Export risk ranking",risk.to_csv(index=False).encode(),"customer_risk_ranking.csv","text/csv")
        st.write("Retention suggestions (rule-based examples, not causal prescriptions)")
        merged=risk.merge(df,on="customer_id")
        merged["suggestion"]=np.where(merged.churn_probability>=.6,
            np.where(merged.get("support_tickets",pd.Series(0,index=merged.index)).fillna(0)>2,"Prioritise service recovery review","Review contract fit and consider a retention conversation"),
            "Continue normal customer engagement")
        st.dataframe(merged[["customer_id","churn_probability","risk_band","suggestion"]].head(100))
    else: st.info("Train the churn model to enable model-based risk ranking.")
    if "monthly_charges" in df:
        months=st.slider("Assumed remaining lifetime (months)",3,60,24)
        discount=st.slider("Monthly discount rate (%)",0.0,2.0,.5,.1)/100
        monthly=df.monthly_charges.fillna(0)
        clv=monthly*months if discount==0 else monthly*((1-(1+discount)**(-months))/discount)
        st.metric("Illustrative average CLV",f"{clv.mean():,.2f}")
        st.caption("Assumption-based estimate using monthly charges and chosen remaining lifetime; not a trained CLV model.")
    st.write("Behaviour analysis")
    if "support_tickets" in df and "churn" in df:
        ticket_values = pd.to_numeric(df["support_tickets"], errors="coerce")
    churn_values = pd.to_numeric(df["churn"], errors="coerce")

    labels = ["0 tickets", "1-2 tickets", "3-5 tickets", "6+ tickets"]

    ticket_bands = pd.cut(
        ticket_values,
        bins=[-1, 0, 2, 5, float("inf")],
        labels=labels
    )

    behaviour_data = pd.DataFrame({
        "Ticket Category": ticket_bands,
        "Churn Rate": churn_values
    })

    behaviour_summary = (
        behaviour_data
        .groupby("Ticket Category", observed=False)["Churn Rate"]
        .mean()
        .reindex(labels)
        .fillna(0)
    )

    st.bar_chart(behaviour_summary)

elif page=="Revenue Scenarios":
    st.subheader("Revenue segmentation, exposure and what-if analysis")
    if "monthly_charges" not in df: st.warning("monthly_charges is required.")
    else:
        a,b,c=st.columns(3)
        with a: retention=st.slider("Hypothetical retention improvement (%)",0,50,10)/100
        with b: preserve=st.slider("Revenue preserved among retained (%)",0,100,70)/100
        with c: charge_change=st.slider("Monthly charge change (%)",-30,30,0)/100
        churn_rate=float(df.churn.mean()) if "churn" in df else 0
        base90=float(df.monthly_charges.fillna(0).sum()*3)
        at_risk=base90*churn_rate; saved=at_risk*retention*preserve
        st.metric("Estimated 90-day revenue at risk",f"{at_risk:,.2f}")
        st.metric("Hypothetical revenue preserved",f"{saved:,.2f}")
        st.metric("Scenario monthly revenue",f"{df.monthly_charges.fillna(0).sum()*(1+charge_change):,.2f}")
        st.caption("These are transparent scenario calculations, not causal estimates or guaranteed outcomes.")
        if "contract_type" in df and "revenue_next_90d" in df: st.bar_chart(df.groupby("contract_type").revenue_next_90d.mean())
        if st.session_state.churn_bundle:
            st.info("For a customer-level revenue-at-risk ranking, combine churn probabilities with customer-specific predicted future revenue in the batch workflow.")

elif page=="Cohort & Profitability":
    st.subheader("Cohort analysis and customer profitability")
    if "signup_date" in df:
        dates=pd.to_datetime(df.signup_date,errors="coerce")
        temp=df.assign(cohort=dates.dt.to_period("Q").astype(str))
        st.write("Customer count by signup cohort"); st.bar_chart(temp.groupby("cohort").customer_id.nunique())
        if "churn" in temp: st.write("Churn rate by cohort"); st.bar_chart(temp.groupby("cohort").churn.mean())
    else: st.info("Add signup_date to enable cohort analysis.")
    if {"service_cost","revenue_next_90d"}.issubset(df.columns):
        p=df[["customer_id","service_cost","revenue_next_90d"]].copy()
        p["estimated_90d_profit"]=p.revenue_next_90d-p.service_cost*3
        st.dataframe(p.sort_values("estimated_90d_profit",ascending=False).head(100))
        st.caption("Assumes service_cost is a monthly cost; verify its period before interpreting.")
    else: st.info("Add service_cost and revenue_next_90d to enable profitability estimates.")

elif page=="Batch Prediction":
    st.subheader("Batch churn and revenue prediction")
    up=st.file_uploader("Upload customer CSV for batch prediction",type=["csv"])
    if up:
        batch,_=clean_data(pd.read_csv(up))
        cb=st.session_state.churn_bundle; rb=st.session_state.revenue_bundle
        if not cb or not rb: st.warning("Train both models first.")
        else:
            try:
                cp=cb["fitted"][cb["best"]]["pipeline"]; rp=rb["fitted"][rb["best"]]["pipeline"]
                cx=engineer(batch[cb["features"]]); rx=engineer(batch[rb["features"]])
                batch["churn_probability"]=cp.predict_proba(cx)[:,1]
                batch["churn_risk"]=batch.churn_probability.apply(risk_band)
                batch["predicted_revenue_next_90d"]=np.maximum(0,rp.predict(rx))
                batch["estimated_revenue_at_risk"]=batch.churn_probability*batch.predicted_revenue_next_90d
                st.dataframe(batch,use_container_width=True)
                st.download_button("Download all batch predictions",batch.to_csv(index=False).encode(),"batch_predictions.csv","text/csv")
                add_history(batch[["customer_id","churn_probability","predicted_revenue_next_90d","estimated_revenue_at_risk"]].assign(timestamp=datetime.now().isoformat()).to_dict("records"))
            except Exception as e: st.error(f"Input schema mismatch. Upload the same predictor columns used during training. {e}")

elif page=="Monitoring & Model Versions":
    st.subheader("New-data monitoring and saved model metadata")
    up=st.file_uploader("Upload newly labelled customer CSV",type="csv")
    if up:
        new,_=clean_data(pd.read_csv(up))
        cb=st.session_state.churn_bundle
        if cb and "churn" in new and new.churn.notna().all():
            try:
                pipe=cb["fitted"][cb["best"]]["pipeline"]; X=engineer(new[cb["features"]]); pred=pipe.predict(X)
                st.metric("New-data accuracy",f"{accuracy_score(new.churn.astype(int),pred):.3f}")
                st.metric("New-data F1",f"{f1_score(new.churn.astype(int),pred,zero_division=0):.3f}")
            except Exception as e: st.error(f"Could not evaluate monitoring file: {e}")
        else: st.info("Monitoring requires actual churn labels and matching predictor columns.")
    meta=[]
    for fn in ["churn_model.joblib","revenue_model.joblib"]:
        path=os.path.join(MODEL_DIR,fn)
        if os.path.exists(path):
            ob=joblib.load(path); meta.append({"file":fn,"model":ob["model_name"],"trained_at":ob["trained_at"]})
    if meta: st.dataframe(pd.DataFrame(meta))
    else: st.info("Train models to create saved model metadata.")

elif page=="Reports & History":
    st.subheader("Prediction history and downloadable reports")
    histpath=os.path.join(OUT,"prediction_history.csv")
    if os.path.exists(histpath):
        hist=pd.read_csv(histpath); st.dataframe(hist)
        st.download_button("Download prediction history CSV",hist.to_csv(index=False).encode(),"prediction_history.csv","text/csv")
    else: st.info("History is created when single or batch predictions are made.")
    lines=[f"Generated: {datetime.now().isoformat()}",f"Rows loaded: {len(df)}","Demo data is synthetic if selected."]
    if st.session_state.churn_bundle: lines.append("Churn model metrics: "+str(st.session_state.churn_bundle["results"]))
    if st.session_state.revenue_bundle: lines.append("Revenue model metrics: "+str(st.session_state.revenue_bundle["results"]))
    pdf=make_pdf(lines)
    st.download_button("Generate/download PDF summary",pdf,"customer_analytics_report.pdf","application/pdf")

elif page=="Feature Catalogue":
    catalogue=[
    ("1–8","Data management & EDA","CSV upload, cleaning, preprocessing, feature engineering, customer analytics, churn analysis, revenue analysis and visualisation."),
    ("9–12","Churn prediction","Binary prediction, probability, four-model comparison and risk bands."),
    ("13–18","Revenue & evaluation","Customer-level revenue prediction, three regressors, revenue insights and evaluation metrics."),
    ("19–20","Dashboard & reports","Streamlit dashboard and CSV prediction reports."),
    ("21–25","Advanced ML","K-Means segmentation, explainability, tuning, threshold selection and labelled-data monitoring."),
    ("26–30","Customer intelligence","CLV estimate, retention suggestions, behaviour, risk ranking and cohorts."),
    ("31–35","Business analytics","What-if scenarios, revenue segments, revenue exposure, retention scenario and profitability."),
    ("36–40","Reporting & operations","Dashboard filters, PDF, batch predictions, history and model metadata.")]
    for nums,title,desc in catalogue:
        with st.expander(f"Features {nums}: {title}"): st.write(desc)

st.divider()
st.caption("Model outputs depend on data quality and target timing. This app is for education and portfolio demonstration, not automated high-stakes customer decisions.")
