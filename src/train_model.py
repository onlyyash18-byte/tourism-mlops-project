import pandas as pd
import joblib
import json
import os
from huggingface_hub import hf_hub_download, HfApi
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

# --- CONFIGURATION ---
# ✅ PASTE YOUR WRITE TOKEN HERE DIRECTLY
HF_TOKEN = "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"
HF_USERNAME = "onlyyash18"

DATA_REPO = f"{HF_USERNAME}/tourism-processed-data"
MODEL_REPO = f"{HF_USERNAME}/tourism-model"

def train_and_tune():
    print("🚀 Starting Model Training Pipeline...")
    
    # ---------------------------------------------------------
    # 1. LOAD TRAIN & TEST DATA (Rubric: Load from HF)
    # ---------------------------------------------------------
    print("\n⬇️ Loading Data from Hugging Face...")
    try:
        train_path = hf_hub_download(repo_id=DATA_REPO, filename="train.csv", repo_type="dataset", token=HF_TOKEN)
        test_path = hf_hub_download(repo_id=DATA_REPO, filename="test.csv", repo_type="dataset", token=HF_TOKEN)
        
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"✅ Data Loaded. Train: {train_df.shape}, Test: {test_df.shape}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return

    # Split X and y
    target = 'ProdTaken'
    X_train = train_df.drop([target], axis=1, errors='ignore')
    y_train = train_df[target]
    X_test = test_df.drop([target], axis=1, errors='ignore')
    y_test = test_df[target]

    # ---------------------------------------------------------
    # 2. DEFINE PIPELINE & PARAMETERS (Rubric: Define model/params)
    # ---------------------------------------------------------
    # Identify columns (ensure these match your data_prep step)
    categorical_features = ['TypeofContact', 'Occupation', 'Gender', 'ProductPitched', 'MaritalStatus', 'Designation']
    numerical_features = ['Age', 'CityTier', 'DurationOfPitch', 'MonthlyIncome', 'PitchSatisfactionScore', 'NumberOfTrips']

    # Preprocessing Pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Base Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(random_state=42))
    ])

    # Define Hyperparameters for Tuning
    param_grid = {
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [10, 20, None],
        'classifier__min_samples_split': [2, 5]
    }

    # ---------------------------------------------------------
    # 3. TUNE MODEL (Rubric: Tune with defined parameters)
    # ---------------------------------------------------------
    print("\n⚙️ Tuning Model with GridSearchCV...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='accuracy', verbose=1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    # ---------------------------------------------------------
    # 4. LOG PARAMETERS (Rubric: Log all tuned parameters)
    # ---------------------------------------------------------
    print("\n📝 Best Parameters Found:")
    print(json.dumps(best_params, indent=2))
    
    # Save params to a file (Experimentation Tracking)
    with open("best_params.json", "w") as f:
        json.dump(best_params, f)

    # ---------------------------------------------------------
    # 5. EVALUATE PERFORMANCE (Rubric: Evaluate model)
    # ---------------------------------------------------------
    print("\n📊 Evaluating on Test Set...")
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"✅ Test Accuracy: {accuracy:.4f}")
    print("Classification Report:\n", report)

    # Save metrics
    with open("metrics.json", "w") as f:
        json.dump({"accuracy": accuracy}, f)

    # ---------------------------------------------------------
    # 6. REGISTER MODEL (Rubric: Register best model in HF)
    # ---------------------------------------------------------
    print("\n⬆️ Registering Best Model to Hugging Face...")
    joblib.dump(best_model, "model.pkl")
    
    api = HfApi()
    try:
        # Create Model Repo
        api.create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True, token=HF_TOKEN)
        
        # Upload Model
        api.upload_file(
            path_or_fileobj="model.pkl", 
            path_in_repo="model.pkl", 
            repo_id=MODEL_REPO, 
            repo_type="model", 
            token=HF_TOKEN
        )
        
        # Upload Metrics & Params (Bonus points for tracking)
        api.upload_file(path_or_fileobj="best_params.json", path_in_repo="best_params.json", repo_id=MODEL_REPO, repo_type="model", token=HF_TOKEN)
        api.upload_file(path_or_fileobj="metrics.json", path_in_repo="metrics.json", repo_id=MODEL_REPO, repo_type="model", token=HF_TOKEN)
        
        print(f"✅ SUCCESS: Model available at https://huggingface.co/{MODEL_REPO}")
        
    except Exception as e:
        print(f"❌ Failed to upload model: {e}")

if __name__ == "__main__":
    train_and_tune()
