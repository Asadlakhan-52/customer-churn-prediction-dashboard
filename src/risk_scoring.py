import pandas as pd
import joblib
from pathlib import Path

# ==========================
# Dynamic Paths
# ==========================
BASE_DIR = Path(__file__).resolve().parent.parent

# ==========================
# Load Data
# ==========================
df = pd.read_csv(
    BASE_DIR / "Data" / "cleaned_telco.csv"
)

print("Dataset Shape:", df.shape)

# ==========================
# Load Model
# ==========================
model = joblib.load(
    BASE_DIR / "models" / "churn_model.pkl"
)

# ==========================
# Load Original Customer IDs
# ==========================
original_df = pd.read_csv(
    BASE_DIR / "Data" / "Telco_Cusomer_Churn.csv"
)

customer_ids = original_df["customerID"]

# ==========================
# Prepare Features
# ==========================
X = df.drop("Churn", axis=1)

# ==========================
# Predict Risk Scores
# ==========================
risk_probabilities = model.predict_proba(X)[:, 1]

risk_scores = (risk_probabilities * 100).round(2)

# ==========================
# Recommendation Engine
# ==========================
def get_recommendation(score):

    if score >= 80:
        return "Immediate Call + 20% Discount"

    elif score >= 60:
        return "Loyalty Reward"

    elif score >= 40:
        return "Personalized Email"

    else:
        return "Regular Follow-up"

recommendations = [
    get_recommendation(score)
    for score in risk_scores
]

# ==========================
# Build Business Report
# ==========================
risk_report = pd.DataFrame({
    "customerID": customer_ids,
    "tenure": original_df["tenure"],
    "MonthlyCharges": original_df["MonthlyCharges"],
    "TotalCharges": original_df["TotalCharges"],
    "RiskScore_Percentage": risk_scores,
    "Recommendation": recommendations
})

# ==========================
# High-Risk Customers
# ==========================
high_risk = risk_report[
    risk_report["RiskScore_Percentage"] >= 80
]

print("\nHigh-Risk Customers:")

print(high_risk.head())

print("\nTotal High-Risk Customers:")

print(len(high_risk))

# ==========================
# Save Reports
# ==========================
reports_dir = BASE_DIR / "reports"

reports_dir.mkdir(exist_ok=True)

risk_report.to_csv(
    reports_dir / "customer_risk_report.csv",
    index=False
)

high_risk.to_csv(
    reports_dir / "high_risk_customers.csv",
    index=False
)

print("\nReports saved successfully!")