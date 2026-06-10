import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_data(filepath):
    print(f"Loading data from {filepath}...")
    # Read CSV, specifying encoding if there are any non-utf-8 characters
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin-1')
        
    # Drop rows with missing values
    df = df.dropna(subset=['email', 'label'])
    
    # Ensure label is integer
    df['label'] = df['label'].astype(int)
    
    return df['email'], df['label']

def train_and_evaluate():
    data_path = os.path.join("data", "raw", "email_spam_data.csv")
    model_dir = "models"
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}. Please run make_dataset.py first.")
        return

    X, y = load_data(data_path)
    
    # Split into train and test sets (80% train, 20% test)
    print("Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Text vectorization using TF-IDF
    print("Vectorizing text data with TF-IDF...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=10000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train Naive Bayes model
    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Predictions and Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Ham (0)', 'Spam (1)']))
    
    # Save the model and vectorizer
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "spam_classifier_nb.pkl")
    vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
    
    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    print("Done!")

if __name__ == '__main__':
    train_and_evaluate()
