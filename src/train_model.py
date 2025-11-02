# src/train_model.py
import joblib
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def load_data():
    X_train, y_train = joblib.load(os.path.join(MODEL_DIR, 'train.joblib'))
    X_val, y_val = joblib.load(os.path.join(MODEL_DIR, 'val.joblib'))
    X_test, y_test = joblib.load(os.path.join(MODEL_DIR, 'test.joblib'))
    return X_train, y_train, X_val, y_val, X_test, y_test

def train_and_save():
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate on validation and test
    for name, X, y in [('val', X_val, y_val), ('test', X_test, y_test)]:
        preds = model.predict(X)
        print(f"=== {name.upper()} Classification Report ===")
        print(classification_report(y, preds, digits=3))
        print("Confusion matrix:\n", confusion_matrix(y, preds))

    # save model
    joblib.dump(model, os.path.join(MODEL_DIR, 'rf_model.joblib'))
    print("Model saved to models/rf_model.joblib")

if __name__ == '__main__':
    train_and_save()
