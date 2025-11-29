from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

def download_and_save_model():
    """
    Downloads a pre-trained model and tokenizer from the Hugging Face Hub
    and saves them to a local directory.
    """
    hub_model_name = "textattack/bert-base-uncased-SST-2"
    local_save_path = "Model/bert-base-uncased-sentiment-analysis-sst2"

    # Create the directory if it doesn't exist
    if not os.path.exists(local_save_path):
        os.makedirs(local_save_path)
        print(f"Created directory: {local_save_path}")

    # Download and save the tokenizer
    print(f"Downloading tokenizer for '{hub_model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(hub_model_name)
    tokenizer.save_pretrained(local_save_path)
    print(f"Tokenizer saved to {local_save_path}")

    # Download and save the model
    print(f"Downloading model for '{hub_model_name}'...")
    model = AutoModelForSequenceClassification.from_pretrained(hub_model_name)
    model.save_pretrained(local_save_path)
    print(f"Model saved to {local_save_path}")

if __name__ == "__main__":
    download_and_save_model()