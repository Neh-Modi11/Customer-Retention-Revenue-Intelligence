# Customer Retention & Revenue Intelligence

## Run on Windows PowerShell

Open this extracted folder in VS Code (the folder containing `app.py` and `requirements.txt`).

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If PowerShell blocks virtual-environment activation, skip the activation command and use:

```powershell
.venv\\Scripts\\python.exe -m pip install -r requirements.txt
.venv\\Scripts\\python.exe -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically.

## Included modules

Overview; Data Quality & EDA; Churn Prediction; Revenue Prediction; Model Evaluation; Customer Segmentation; Explainability & Tuning; Customer Intelligence; Revenue Scenarios; Cohort & Profitability; Batch Prediction; Monitoring & Model Versions; Reports & History; Feature Catalogue.

## Data

The project includes synthetic demo data at `data/raw/demo_customers.csv`. You can upload your own CSV from the sidebar. Expected modelling targets are `churn` (0/1) and `revenue_next_90d` (numeric). This is an educational portfolio project; validate models before business use.

## Application Screenshots

The following screenshots demonstrate the Customer Retention & Revenue Intelligence application, including its dashboards, machine learning modules, customer analytics and reporting features.

### Application Interface

![Application Screenshot 1](screenshots/CIARR/Screenshot%20filename.png)