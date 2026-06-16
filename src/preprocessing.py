import pandas as pd
import logging
from pathlib import Path

# 1. Setup Professional Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_and_clean_data(input_path: Path, output_path: Path):
    """
    Loads Telco churn data, applies cleaning and encoding, 
    and saves the processed dataset ready for modeling.
    """
    try:
        logging.info(f"Loading raw dataset from {input_path.name}...")
        df = pd.read_csv(input_path)
        logging.info(f"Original Data Shape: {df.shape}")

        # 2. Handle TotalCharges (New customers have 0 tenure, so 0 charges)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        missing_charges = df["TotalCharges"].isnull().sum()
        if missing_charges > 0:
            logging.info(f"Found {missing_charges} missing values in TotalCharges. Filling with 0.")
            df["TotalCharges"] = df["TotalCharges"].fillna(0)

        # 3. Convert Target Variable
        df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

        # 4. Drop Identifier
        if "customerID" in df.columns:
            df.drop(columns=["customerID"], inplace=True)
            logging.info("Dropped customerID column.")

        # 5. Enterprise Encoding: One-Hot Encoding for Nominal Data
        # drop_first=True prevents the "dummy variable trap" (multicollinearity)
        categorical_cols = df.select_dtypes(include=["object", "string"]).columns
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        logging.info(f"Applied One-Hot Encoding. New Feature Count: {df.shape[1]}")

        # 6. Save Cleaned Data
        # Ensure the output directory exists before saving
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logging.info(f"Successfully saved cleaned dataset to {output_path.name}!\n")

    except FileNotFoundError:
        logging.error(f"Could not find the file at {input_path}. Please check your path.")
    except Exception as e:
        logging.error(f"An unexpected error occurred during preprocessing: {e}")

if __name__ == "__main__":
    # 7. Robust Path Handling (Resolves relative to this script's location)
    # This assumes the script is inside the 'src/' folder
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    INPUT_FILE = BASE_DIR / "Data" / "Telco_Cusomer_Churn.csv"
    OUTPUT_FILE = BASE_DIR / "Data" / "cleaned_telco.csv"

    # Execute the pipeline
    load_and_clean_data(INPUT_FILE, OUTPUT_FILE)