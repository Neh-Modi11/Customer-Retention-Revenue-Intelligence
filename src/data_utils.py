from __future__ import annotations
import numpy as np
import pandas as pd

def make_demo_data(n: int = 1600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    age = rng.integers(18, 76, n)
    monthly = np.round(rng.uniform(25, 180, n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
    support = rng.choice(["Yes", "No"], n, p=[.43, .57])
    internet = rng.choice(["Fiber", "DSL", "None"], n)
    payment = rng.choice(["Credit card", "Bank transfer", "Electronic check"], n)
    usage = np.round(rng.gamma(4, 18, n), 1)
    late = rng.poisson(1.1, n)
    tickets = rng.poisson(1.2, n)
    total_charges = np.round(monthly * tenure, 2)
    service_cost = np.round(monthly * rng.uniform(.25, .55, n), 2)
    logit = -1.8 + .025*(monthly-80) - .035*tenure + .65*(contract=="Month-to-month") + .5*(support=="No") + .18*late
    probability = 1/(1+np.exp(-logit))
    churn = (rng.random(n) < probability).astype(int)
    revenue = np.maximum(0, monthly*3*(1-.55*churn) + rng.normal(0,35,n))
    signup = pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0,1800,n),unit="D")
    return pd.DataFrame({
        "customer_id":[f"C{i:05d}" for i in range(1,n+1)],
        "age":age,"tenure_months":tenure,"monthly_charges":monthly,
        "total_charges":total_charges,"contract_type":contract,
        "internet_service":internet,"tech_support":support,"payment_method":payment,
        "monthly_usage_gb":usage,"late_payments_6m":late,"support_tickets":tickets,
        "service_cost":service_cost,"churn":churn,
        "revenue_next_90d":np.round(revenue,2),"signup_date":signup
    })

def clean_data(frame: pd.DataFrame):
    notes=[]
    df=frame.copy()
    df.columns=[str(c).strip().lower().replace(" ","_").replace("-","_") for c in df.columns]
    if df.empty:
        raise ValueError("The uploaded customer dataset is empty.")
    if "customer_id" not in df:
        df.insert(0,"customer_id",[f"C{i:05d}" for i in range(1,len(df)+1)])
        notes.append("Generated customer_id because the source file did not include one.")
    for col in df.select_dtypes(include=["object"]).columns:
        df[col]=df[col].replace(r"^\\s*$",np.nan,regex=True)
    if "churn" in df:
        df["churn"]=pd.to_numeric(df["churn"],errors="coerce")
    if "revenue_next_90d" in df:
        df["revenue_next_90d"]=pd.to_numeric(df["revenue_next_90d"],errors="coerce")
    if "signup_date" in df:
        df["signup_date"]=pd.to_datetime(df["signup_date"],errors="coerce")
    duplicates=int(df.duplicated(subset=["customer_id"]).sum())
    if duplicates:
        df=df.drop_duplicates(subset=["customer_id"],keep="last")
        notes.append(f"Removed {duplicates} duplicate customer_id records.")
    if "churn" in df:
        invalid=~df["churn"].isin([0,1]) & df["churn"].notna()
        if invalid.any():
            df.loc[invalid,"churn"]=np.nan
            notes.append(f"Set {int(invalid.sum())} invalid churn labels to missing.")
    notes.append(f"Dataset ready: {len(df):,} rows and {len(df.columns)} columns.")
    return df.reset_index(drop=True),notes
