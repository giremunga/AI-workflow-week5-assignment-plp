# AI Workflow Assignment - Example Project

## Project structure
- `data/` sample CSV dataset
- `notebooks/` exploratory notebook
- `src/` preprocessing, training, API, utils
- `models/` saved models and encoders (generated)
- `docs/assignment.pdf` final PDF for submission

## Quickstart
1. Create & activate a virtual environment (recommended)
   - `python -m venv venv`
   - `source venv/bin/activate` (Linux/Mac) or `.\venv\Scripts\activate` (Windows)
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Preprocess data:
   - `python src/preprocess.py`
4. Train model:
   - `python src/train_model.py`
5. Run API locally:
   - `python src/predict_api.py`
6. Test prediction:
   - `curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '<json>'`

## Notes
- This is a minimal example for learning. Replace sample data with real data only if you have permission.
- For production/hospital deployments, follow security/HIPAA rules, don't expose Flask directly to the internet, and use authentication.
