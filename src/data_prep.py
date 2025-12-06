import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from huggingface_hub import HfApi, hf_hub_download
import os

# --- CONFIGURATION ---
HF_TOKEN = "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" 

HF_USERNAME = "onlyyash18"
RAW_REPO = f"{HF_USERNAME}/tourism-raw-data"
PROCESSED_REPO = f"{HF_USERNAME}/tourism-processed-data"

def perform_eda_and_cleaning():
    print("🚀 Starting Data Preparation Pipeline...")

    # ---------------------------------------------------------
    # 1. LOAD DATA
    # ---------------------------------------------------------
    print("\n⬇️ Loading raw dataset from Hugging Face...")
    try:
        file_path = hf_hub_download(
            repo_id=RAW_REPO, 
            filename="data/Tourism.csv", 
            repo_type="dataset", 
            token=HF_TOKEN
        )
        df = pd.read_csv(file_path)
        print(f"✅ Data Loaded. Shape: {df.shape}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return

    # ---------------------------------------------------------
    # 2. PERFORM EDA (Exploratory Data Analysis)
    # ---------------------------------------------------------
    print("\n📊 --- EDA SUMMARY (PRE-CLEANING) ---")
    print(f"Duplicates found: {df.duplicated().sum()}")
    print("\nMissing Values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    
    # ---------------------------------------------------------
    # 3. DATA CLEANING & PREPROCESSING
    # ---------------------------------------------------------
    print("\n🧹 --- STARTING DATA CLEANING ---")

    if 'CustomerID' in df.columns:
        df.drop(columns=['CustomerID'], inplace=True)
        print(" -> Dropped 'CustomerID'")

    # Fix 'Fe Male' typo
    df['Gender'] = df['Gender'].replace('Fe Male', 'Female')
    
    # Standardize MaritalStatus
    df['MaritalStatus'] = df['MaritalStatus'].replace('Single', 'Unmarried')

    # Imputations
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['TypeofContact'].fillna(df['TypeofContact'].mode()[0], inplace=True)
    df['DurationOfPitch'].fillna(df['DurationOfPitch'].median(), inplace=True)
    df['NumberOfFollowups'].fillna(df['NumberOfFollowups'].mode()[0], inplace=True)
    df['PreferredPropertyStar'].fillna(df['PreferredPropertyStar'].mode()[0], inplace=True)
    df['NumberOfTrips'].fillna(df['NumberOfTrips'].median(), inplace=True)
    df['NumberOfChildrenVisiting'].fillna(0, inplace=True)
    df['MonthlyIncome'].fillna(df['MonthlyIncome'].median(), inplace=True)
    
    print(" -> Imputed missing values for all columns.")

    # ---------------------------------------------------------
    # 4. DATA SPLITTING
    # ---------------------------------------------------------
    print("\n✂️ Splitting Data into Train (80%) and Test (20%)...")
    
    # Check if target column exists before splitting
    if 'ProdTaken' in df.columns:
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['ProdTaken'])
    else:
        print("⚠️ 'ProdTaken' column not found. Performing random split.")
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    
    print(f"Train Shape: {train_df.shape}")
    print(f"Test Shape: {test_df.shape}")

    # Save Locally
    train_df.to_csv("train.csv", index=False)
    test_df.to_csv("test.csv", index=False)
    print("✅ Files saved locally: train.csv, test.csv")

    # ---------------------------------------------------------
    # 5. UPLOAD TO HUGGING FACE
    # ---------------------------------------------------------
    print("\n⬆️ Uploading processed datasets to Hugging Face...")
    
    try:
        api = HfApi()
        
        # Create Repo
        print(f"Creating/Checking Repo: {PROCESSED_REPO}...")
        api.create_repo(repo_id=PROCESSED_REPO, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
        
        # Upload Train
        print("Uploading train.csv...")
        api.upload_file(
            path_or_fileobj="train.csv", 
            path_in_repo="train.csv", 
            repo_id=PROCESSED_REPO, 
            repo_type="dataset", 
            token=HF_TOKEN
        )
        
        # Upload Test
        print("Uploading test.csv...")
        api.upload_file(
            path_or_fileobj="test.csv", 
            path_in_repo="test.csv", 
            repo_id=PROCESSED_REPO, 
            repo_type="dataset", 
            token=HF_TOKEN
        )
        
        print(f"✅ SUCCESS: Processed data available at https://huggingface.co/datasets/{PROCESSED_REPO}")
        
    except Exception as e:
        print(f"❌ FAILED to upload: {e}")
        print("💡 Check that your Token has 'WRITE' permissions.")

if __name__ == "__main__":
    perform_eda_and_cleaning()
