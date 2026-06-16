import pandas as pd
import joblib
import logging
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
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

def optimize_and_select_model(input_path: Path, output_model_path: Path):
    """
    Loads data, performs hyperparameter tuning on multiple pipelines via GridSearchCV,
    evaluates using F1-score, and saves the absolute best pipeline for deployment.
    """
    try:
        logging.info("Loading cleaned dataset for optimization...")
        df = pd.read_csv(input_path)

        X = df.drop("Churn", axis=1)
        y = df["Churn"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        logging.info(f"Training Data Shape: {X_train.shape}")

        # 2. Define Consistent Pipelines
        # Wrapping RF in a pipeline even if it doesn't strictly need scaling ensures
        # the downstream Streamlit app always interacts with a uniform 'Pipeline' object.
        pipelines = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42))
            ]),
            "Random Forest": Pipeline([
                # RF doesn't require scaling, but passing it through a 'passthrough' or 
                # even scaling it won't hurt, and it keeps the architecture identical.
                ("scaler", StandardScaler()), 
                ("model", RandomForestClassifier(class_weight="balanced", random_state=42))
            ])
        }

        # 3. Define Parameter Grids (Note the 'model__' prefix to target the pipeline step)
        param_grids = {
            "Logistic Regression": {
                "model__C": [0.01, 0.1, 1, 10],
                "model__solver": ["lbfgs", "liblinear"]
            },
            "Random Forest": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
                "model__min_samples_leaf": [1, 2]
            }
        }

        best_overall_model = None
        best_overall_f1 = 0
        best_model_name = ""

        # 4. Execute Grid Search for all models
        for name in pipelines.keys():
            logging.info(f"Starting GridSearchCV for {name}...")
            
            grid_search = GridSearchCV(
                estimator=pipelines[name],
                param_grid=param_grids[name],
                cv=5,
                scoring="f1",
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            # The best_estimator_ is the fully trained pipeline with the best params
            best_pipeline = grid_search.best_estimator_
            predictions = best_pipeline.predict(X_test)
            
            f1 = f1_score(y_test, predictions)
            
            print(f"\n{'='*40}")
            print(f"Optimized {name}")
            print(f"{'='*40}")
            print(f"Best Parameters: {grid_search.best_params_}")
            print(f"Accuracy : {accuracy_score(y_test, predictions):.4f}")
            print(f"Precision: {precision_score(y_test, predictions):.4f}")
            print(f"Recall   : {recall_score(y_test, predictions):.4f}")
            print(f"F1 Score : {f1:.4f}")
            print("\nClassification Report:\n", classification_report(y_test, predictions))

            if f1 > best_overall_f1:
                best_overall_f1 = f1
                best_overall_model = best_pipeline
                best_model_name = name

        # 5. Save the Ultimate Champion
        logging.info(f"Champion Model: {best_model_name} (F1: {best_overall_f1:.4f})")
        
        output_model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_overall_model, output_model_path)
        logging.info(f"Optimized pipeline saved successfully to {output_model_path.name}!")

    except Exception as e:
        logging.error(f"An error occurred during optimization: {e}")

if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    
    INPUT_FILE = BASE_DIR / "Data" / "cleaned_telco.csv"
    MODEL_FILE = BASE_DIR / "models" / "churn_model.pkl"

    optimize_and_select_model(INPUT_FILE, MODEL_FILE)