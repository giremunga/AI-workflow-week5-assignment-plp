# src/utils.py
import joblib
import os
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def load_model():
    return joblib.load(os.path.join(MODEL_DIR, 'rf_model.joblib'))

def load_encoder():
    enc_path = os.path.join(MODEL_DIR, 'cat_encoder.joblib')
    if os.path.exists(enc_path):
        return joblib.load(enc_path)
    return None

def preprocess_single(row: dict):
    """
    row: dict of raw features, e.g.
    {'age':72,'sex':'M','admission_type':'emergency', ...}
    """
    # For simplicity, assume keys match sample_data features (except patient_id and label)
    df = pd.DataFrame([row])
    # Load encoder if exists
    encoder = load_encoder()
    if encoder is not None:
        cat_cols = [c for c in df.columns if df[c].dtype == object or isinstance(df[c].iloc[0], str)]
        if cat_cols:
            enc = encoder.transform(df[cat_cols])
            enc_cols = encoder.get_feature_names_out(cat_cols)
            df_enc = pd.DataFrame(enc, columns=enc_cols)
            df = pd.concat([df.drop(columns=cat_cols).reset_index(drop=True), df_enc.reset_index(drop=True)], axis=1)
    return df
