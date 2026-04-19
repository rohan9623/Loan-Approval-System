"""Train (or retrain) the loan eligibility model and save artifacts."""
from loan_model import train_and_save

if __name__ == "__main__":
    pipe = train_and_save()
    print("Training complete. Saved:", pipe)
