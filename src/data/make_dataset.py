import pandas as pd
import os

def download_enron_dataset(output_filepath):
    """Downloads the Enron spam dataset and saves it to the raw data folder."""
    url = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.csv"
    print(f"Downloading data from {url}...")
    try:
        df = pd.read_csv(url)
        # The dataset has many columns, we mainly need 'text' (or 'Message') and 'Spam/Ham'
        # Let's clean it up slightly and save it
        print("Data downloaded successfully. Saving to raw folder...")
        # Check if directories exist
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        df.to_csv(output_filepath, index=False)
        print(f"Data saved to {output_filepath}")
    except Exception as e:
        print(f"Failed to download data: {e}")

if __name__ == '__main__':
    # Ensure we are running from project root
    raw_data_path = os.path.join("data", "raw", "enron_spam_data.csv")
    download_enron_dataset(raw_data_path)
