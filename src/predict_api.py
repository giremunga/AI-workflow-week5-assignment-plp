# src/predict_api.py
from flask import Flask, request, jsonify
from src.utils import load_model, preprocess_single
import traceback

app = Flask(__name__)
model = load_model()

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json  # expect a JSON object with features
        # Preprocess single record
        X = preprocess_single(data)
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0].tolist() if hasattr(model, "predict_proba") else None
        return jsonify({'prediction': int(pred), 'probabilities': prob})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(port=5000, debug=True)
