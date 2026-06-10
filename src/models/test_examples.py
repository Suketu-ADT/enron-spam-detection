import sys
import os

# Allow importing from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.models.predict_model import load_model_and_vectorizer, predict_email

def test():
    model, vectorizer = load_model_and_vectorizer()
    if not model or not vectorizer:
        print("Failed to load model and vectorizer.")
        return
        
    test_emails = [
        # Case 1: Clear Ham (Safe email)
        "Hi Suketu, hope you are doing well. Are we still on for our project call today at 3 PM? Let me know. Thanks!",
        
        # Case 2: Clear Spam
        "Congratulations! You have been selected to win a free $1000 Amazon Gift Card. Click here to claim your reward immediately! Limited time offer.",
        
        # Case 3: Spam-ish email
        "Buy cheap watches now! Click link for 90% discount on luxury brands! Free shipping worldwide."
    ]
    
    print("Testing Spam Detector Model on sample emails:")
    print("=" * 60)
    for i, email in enumerate(test_emails, 1):
        prediction, prob = predict_email(email, model, vectorizer)
        print(f"Test Case {i}:")
        print(f"Email Text: \"{email}\"")
        print(f"Prediction: {prediction.upper()}")
        print(f"Spam Probability: {prob:.2f}%")
        print("-" * 60)

if __name__ == '__main__':
    test()
