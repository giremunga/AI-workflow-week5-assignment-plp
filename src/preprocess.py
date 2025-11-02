# src/preprocess.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sample_data.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def simple_preprocess(df):
    # Drop patient_id (identifier)
    X = df.drop(columns=['patient_id', 'readmitted_30d'])
    y = df['readmitted_30d']

    # Fill missing numeric with median (if any)
    numeric_cols = X.select_dtypes(include=['int64','float64']).columns.tolist()
    for c in numeric_cols:
        X[c] = X[c].fillna(X[c].median())

    # Simple encoding for categorical columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    if cat_cols:
        encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
        encoded = encoder.fit_transform(X[cat_cols])
        encoded_cols = encoder.get_feature_names_out(cat_cols)
        df_encoded = pd.DataFrame(encoded, columns=encoded_cols, index=X.index)
        X = pd.concat([X.drop(columns=cat_cols), df_encoded], axis=1)
        # save encoder for production
        joblib.dump(encoder, os.path.join(OUTPUT_DIR, 'cat_encoder.joblib'))

    return X, y

def train_test_split_save(X, y, test_size=0.15, val_size=0.15, random_state=42):
    # split train+temp -> then split temp into val and test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=(test_size+val_size), random_state=random_state, stratify=y)
    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=relative_val, random_state=random_state, stratify=y_temp)

    # save
    joblib.dump((X_train, y_train), os.path.join(OUTPUT_DIR, 'train.joblib'))
    joblib.dump((X_val, y_val), os.path.join(OUTPUT_DIR, 'val.joblib'))
    joblib.dump((X_test, y_test), os.path.join(OUTPUT_DIR, 'test.joblib'))
    print("Saved train/val/test to models/")

if __name__ == '__main__':
    df = load_data()
    X, y = simple_preprocess(df)
    train_test_split_save(X, y)
