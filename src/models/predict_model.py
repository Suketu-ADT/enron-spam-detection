import joblib
import os

def load_model_and_vectorizer(model_dir="models"):
    model_path = os.path.join(model_dir, "spam_classifier_nb.pkl")
    vectorizer_path = os.path.join(model_dir, "tfidf_vectorizer.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        print("Error: Model or vectorizer not found. Please run train_model.py first.")
        return None, None
        
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

def predict_email(text, model, vectorizer):
    """Predicts if an email is spam or ham."""
    # Transform the text using the loaded vectorizer
    text_vec = vectorizer.transform([text])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    
    # Get probabilities
    proba = model.predict_proba(text_vec)[0]
    spam_prob = proba[1] * 100
    
    return "Spam" if prediction == 1 else "Ham", spam_prob

if __name__ == "__main__":
    print("Loading Spam Detector Model...\n")
    model, vectorizer = load_model_and_vectorizer()
    
    if model and vectorizer:
        print("Model loaded successfully!")
        print("-" * 50)
        print("Enter an email message to classify (or type 'quit' to exit):")
        
        while True:
            user_input = input("\nEmail text: ")
            if user_input.lower() in ['quit', 'exit']:
                break
                
            if not user_input.strip():
                continue
                
            prediction, spam_prob = predict_email(user_input, model, vectorizer)
            
            print("\n>>> PREDICTION RESULT <<<")
            if prediction == "Spam":
                print(f"Classification: SPAM")
            else:
                print(f"Classification: HAM (Safe)")
            print(f"Spam Probability: {spam_prob:.2f}%")
            print("-" * 50)
