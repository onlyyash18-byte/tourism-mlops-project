import os
from huggingface_hub import HfApi

# Configuration
HF_TOKEN = os.getenv("MyFirstToken")
HF_USERNAME = "onlyyash18" # <--- REPLACE THIS LATER
DATASET_NAME = "tourism-raw-data"

def register_data():
    api = HfApi()
    
    # Create the dataset repo (if it doesn't exist)
    repo_id = f"{HF_USERNAME}/{DATASET_NAME}"
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
    
    # Upload the file
    api.upload_file(
        path_or_fileobj="tourism_project/data/Tourism.csv",
        path_in_repo="data/Tourism.csv",
        repo_id=repo_id,
        repo_type="dataset",
        token=HF_TOKEN
    )
    print(f"✅ Data registered at {repo_id}")

if __name__ == "__main__":
    register_data()
