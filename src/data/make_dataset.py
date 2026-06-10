import urllib.request
import os

def download_email_spam_dataset(output_filepath):
    """Downloads a smaller, clean email spam dataset in CSV format."""
    url = "https://raw.githubusercontent.com/RimAmarat/email_spam_detection/main/spam_or_not_spam.csv"
    print(f"Downloading data from {url}...")
    try:
        os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
        
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            data = response.read()
            
        with open(output_filepath, 'wb') as f:
            f.write(data)
            
        print(f"Data saved successfully to {output_filepath}")
    except Exception as e:
        print(f"Failed to download data: {e}")

if __name__ == '__main__':
    raw_data_path = os.path.join("data", "raw", "email_spam_data.csv")
    download_email_spam_dataset(raw_data_path)
