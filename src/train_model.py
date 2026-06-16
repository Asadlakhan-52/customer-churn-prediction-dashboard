import pandas as pd
import joblib
import logging
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 1. Setup Professional Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def train_and_evaluate_models(input_path: Path, model_output_path: Path):
    """
    Loads processed data, trains multiple models using ML pipelines, 
    evaluates them focusing on F1-score, and saves the best model.
    """
    try:
        logging.info("Loading cleaned dataset...")
        df = pd.read_csv(input_path)

        # 2. Separate Features and Target
        X = df.drop("Churn", axis=1)
        y = df["Churn"]

        # 3. Stratified Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        logging.info(f"Training Size: {X_train.shape} | Testing Size: {X_test.shape}")

        # 4. Define Formal Pipelines (Scaling + Algorithm)
        # Tree-based models don't strictly need scaling, but Logistic Regression does.
        # Pipelines ensure the scaler is saved WITH the model.
        pipelines = {
            "Logistic Regression": Pipeline([
                ('scaler', StandardScaler()),
                ('classifier', LogisticRegression(max_iter=1000, random_state=42))
            ]),
            "Decision Tree": Pipeline([
                ('classifier', DecisionTreeClassifier(random_state=42))
            ]),
            "Random Forest": Pipeline([
                ('classifier', RandomForestClassifier(random_state=42))
            ])
        }

        best_model = None
        best_f1 = 0
        best_model_name = ""

        # 5. Train and Evaluate
        for name, pipeline in pipelines.items():
            logging.info(f"Training {name}...")
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(y_test, predictions)
            recall = recall_score(y_test, predictions)
            f1 = f1_score(y_test, predictions)

            print(f"\n{'='*40}")
            print(f"{name} Performance")
            print(f"{'='*40}")
            print(f"Accuracy  : {accuracy:.4f}")
            print(f"Precision : {precision:.4f} (When predicting churn, how often is it right?)")
            print(f"Recall    : {recall:.4f} (Out of all real churners, how many did it catch?)")
            print(f"F1 Score  : {f1:.4f}")
            print(classification_report(y_test, predictions))

            # Optimizng for F1-Score instead of Accuracy
            if f1 > best_f1:
                best_f1 = f1
                best_model = pipeline
                best_model_name = name

        # 6. Save the Best Model Pipeline
        logging.info(f"Best Model Selected: {best_model_name} with F1-Score: {best_f1:.4f}")
        
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, model_output_path)
        logging.info(f"Best model pipeline saved successfully to {model_output_path.name}!")

    except Exception as e:
        logging.error(f"An error occurred during model training: {e}")

if __name__ == "__main__":
    # Robust Path Handling
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    INPUT_FILE = BASE_DIR / "Data" / "cleaned_telco.csv"
    MODEL_FILE = BASE_DIR / "models" / "churn_model.pkl"

    train_and_evaluate_models(INPUT_FILE, MODEL_FILE)