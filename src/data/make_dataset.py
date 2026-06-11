import os
import pandas as pd
from datasets import load_dataset

def download_email_spam_dataset(output_filepath):
    """Downloads the large Enron email spam dataset and saves it to CSV."""
    print("Downloading Enron spam dataset from Hugging Face...")
    try:
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        
        # Load the Enron dataset
        dataset = load_dataset("SetFit/enron_spam")
        
        # Combine train and test to create our raw dataset
        train_df = pd.DataFrame(dataset['train'])
        test_df = pd.DataFrame(dataset['test'])
        df = pd.concat([train_df, test_df], ignore_index=True)
        
        # Rename 'text' column to 'email' to match train_model.py
        if 'text' in df.columns:
            df = df.rename(columns={'text': 'email'})
            
        # Save to CSV
        df.to_csv(output_filepath, index=False, encoding='utf-8')
        
        print(f"Data saved successfully to {output_filepath}")
        print(f"Total records downloaded: {len(df)}")
    except Exception as e:
        print(f"Failed to download data: {e}")

if __name__ == '__main__':
    raw_data_path = os.path.join("data", "raw", "email_spam_data.csv")
    download_email_spam_dataset(raw_data_path)
