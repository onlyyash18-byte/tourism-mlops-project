from huggingface_hub import HfApi
import os

# --- CONFIGURATION ---
# ✅ PASTE TOKEN HERE
HF_TOKEN = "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"
HF_USERNAME = "onlyyash18"
SPACE_NAME = "tourism-prediction-app" # Create this Space on HF first!

def deploy_to_spaces():
    print(f"🚀 Deploying to Hugging Face Space: {SPACE_NAME}...")
    api = HfApi()
    
    # Define the Space ID
    repo_id = f"{HF_USERNAME}/{SPACE_NAME}"
    
    try:
        # Upload the entire 'deployment' folder content to the Space
        api.upload_folder(
            folder_path="tourism_project/deployment",
            repo_id=repo_id,
            repo_type="space",
            token=HF_TOKEN
        )
        print(f"✅ Deployment Successful! View your app here: https://huggingface.co/spaces/{repo_id}")
        
    except Exception as e:
        print(f"❌ Deployment Failed: {e}")
        print("💡 Tip: Make sure you created the Space on Hugging Face and selected 'Docker' as the SDK.")

if __name__ == "__main__":
    deploy_to_spaces()
