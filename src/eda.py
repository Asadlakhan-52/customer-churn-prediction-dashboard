import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from pathlib import Path

# 1. Setup Professional Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def save_plot(fig, filename: str, output_dir: Path):
    """Helper function to save plots cleanly and close them."""
    filepath = output_dir / filename
    fig.savefig(filepath, bbox_inches="tight", dpi=300)  # High resolution for portfolios
    plt.close(fig)
    logging.info(f"Saved: {filename}")

def generate_eda_reports(input_path: Path, reports_dir: Path):
    """
    Loads raw data, performs targeted Exploratory Data Analysis,
    and saves high-resolution visualizations for business reporting.
    """
    try:
        logging.info("Loading raw dataset for EDA...")
        df = pd.read_csv(input_path)

        # Basic prep just for human-readable plotting
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
        
        reports_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid") # Professional styling

        # ======================
        # 1. Churn Distribution
        # ======================
        fig1 = plt.figure(figsize=(6, 4))
        sns.countplot(x="Churn", data=df, palette="Set2")
        plt.title("Customer Churn Distribution", pad=15, fontweight='bold')
        save_plot(fig1, "churn_distribution.png", reports_dir)

        # ======================
        # 2. Monthly Charges vs Churn
        # ======================
        fig2 = plt.figure(figsize=(8, 5))
        sns.boxplot(x="Churn", y="MonthlyCharges", data=df, palette="Set2")
        plt.title("Monthly Charges vs Churn", pad=15, fontweight='bold')
        save_plot(fig2, "monthly_charges_vs_churn.png", reports_dir)

        # ======================
        # 3. Tenure vs Churn
        # ======================
        fig3 = plt.figure(figsize=(8, 5))
        sns.boxplot(x="Churn", y="tenure", data=df, palette="Set2")
        plt.title("Tenure vs Churn", pad=15, fontweight='bold')
        save_plot(fig3, "tenure_vs_churn.png", reports_dir)

        # ======================
        # 4. Categorical Drivers
        # ======================
        fig4, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        sns.countplot(x="Contract", hue="Churn", data=df, palette="Set2", ax=axes[0])
        axes[0].set_title("Contract Type vs Churn", fontweight='bold')
        
        sns.countplot(x="PaymentMethod", hue="Churn", data=df, palette="Set2", ax=axes[1])
        axes[1].set_title("Payment Method vs Churn", fontweight='bold')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        save_plot(fig4, "categorical_drivers.png", reports_dir)

       # ======================
        # 5. Business Value: Targeted Correlation
        # ======================
        logging.info("Calculating targeted correlations...")
        corr_df = df.copy()
        
        # THE FIX: Drop customerID so pandas doesn't create 7000 dummy columns
        if "customerID" in corr_df.columns:
            corr_df.drop(columns=["customerID"], inplace=True)

        corr_df["Churn"] = corr_df["Churn"].map({"No": 0, "Yes": 1})
        corr_df = pd.get_dummies(corr_df, drop_first=True)
        
        # Get correlation with Churn specifically, drop Churn itself, and sort
        churn_corr = corr_df.corr()["Churn"].drop("Churn").sort_values(ascending=False)

        fig5 = plt.figure(figsize=(10, 8))
        # Note: Added hue=churn_corr.index and legend=False to prevent the yellow warning here too!
        sns.barplot(x=churn_corr.values, y=churn_corr.index, palette="coolwarm", hue=churn_corr.index, legend=False)
        plt.title("Feature Correlation with Customer Churn", pad=15, fontweight='bold')
        plt.xlabel("Correlation Coefficient")
        save_plot(fig5, "churn_feature_correlation.png", reports_dir)

        logging.info("All EDA reports generated successfully!")

    except Exception as e:
        logging.error(f"An error occurred during EDA: {e}")

if __name__ == "__main__":
    # Robust Path Handling
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    # Notice we load the RAW data, not the cleaned data
    INPUT_FILE = BASE_DIR / "Data" / "Telco_Cusomer_Churn.csv"
    REPORTS_DIR = BASE_DIR / "reports"

    generate_eda_reports(INPUT_FILE, REPORTS_DIR)