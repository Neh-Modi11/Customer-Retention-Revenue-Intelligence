# Customer Retention & Revenue Intelligence

An interactive machine learning application for customer churn prediction, revenue forecasting, customer segmentation, and business intelligence.

## Project Overview

Customer Retention & Revenue Intelligence is a Python-based application developed using Streamlit and Machine Learning.

The application helps analyze customer behaviour, identify potential customer churn, predict revenue trends, and generate useful business insights through interactive dashboards.

## Key Features

The application contains 14 modules:

1. Overview Dashboard
2. Data Quality & Exploratory Data Analysis
3. Customer Churn Prediction
4. Revenue Prediction
5. Model Evaluation
6. Customer Segmentation
7. Explainability & Model Tuning
8. Customer Intelligence & Business Intelligence
9. Revenue Scenarios
10. Cohort & Profitability Analysis
11. Batch Prediction
12. Monitoring & Model Versions
13. Reports & History
14. Feature Catalogue

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- ReportLab

## Project Structure

```text
Customer_Intelligence_Final_Project/
│
├── data/
│   └── raw/
│       └── demo_customers.csv
│
├── models/
├── outputs/
├── src/
│   ├── __init__.py
│   └── data_utils.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore

## Installation & Execution

Follow these steps to run the project on your local machine.

## Installation & Execution

Follow these steps to run the project on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Neh-Modi11/Customer-Retention-Revenue-Intelligence.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Customer-Retention-Revenue-Intelligence
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Required Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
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

![Customer Intelligence Dashboard](screenshots/CIARR/Screenshot%202026-12-24%20100817.png)
