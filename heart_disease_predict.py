import pandas as pd
import pickle
import logging
from datetime import datetime
import os
import json

# Set up logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'logs/predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)

# 1) Load the clean, retrained pipeline
try:
    with open("heart_disease_best_model.pkl", "rb") as f:
        model_pipeline = pickle.load(f)
    logging.info("Successfully loaded the model")
except Exception as e:
    logging.error(f"Error loading model: {str(e)}")
    raise

# 2) Define a valid new patient
new_patient = {
    'age':     110,
    'sex':     1,
    'cp':      3,
    'trestbps':140,
    'chol':    240,
    'fbs':     0,
    'restecg': 1,
    'thalach': 150,
    'exang':   0,
    'oldpeak': 6.5,
    'slope':   2,
    'ca':      0,
    'thal':    2
}

# Log the input data
logging.info(f"Processing prediction for patient with features: {new_patient}")

# 3) Build DataFrame with the exact feature names
feature_cols = [
    'age','sex','cp','trestbps','chol','fbs',
    'restecg','thalach','exang','oldpeak','slope','ca','thal'
]
new_df = pd.DataFrame([new_patient], columns=feature_cols)

# 4) Predict
try:
    pred = model_pipeline.predict(new_df)[0]
    prob = model_pipeline.predict_proba(new_df)[0] if hasattr(model_pipeline.named_steps['classifier'], "predict_proba") else None
    
    # Log the prediction results
    prediction_result = {
        "prediction": int(pred),
        "prediction_label": "Heart Disease" if pred==1 else "No Heart Disease",
        "probabilities": {
            "no_disease": float(prob[0]) if prob is not None else None,
            "disease": float(prob[1]) if prob is not None else None
        } if prob is not None else None,
        "timestamp": datetime.now().isoformat(),
        "input_features": new_patient
    }
    
    # Save prediction to JSON
    os.makedirs('predictions', exist_ok=True)
    prediction_file = f'predictions/prediction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    with open(prediction_file, 'w') as f:
        json.dump(prediction_result, f, indent=4)
    
    logging.info(f"Prediction saved to {prediction_file}")
    
    print("Prediction:", pred, "-->", "Heart Disease" if pred==1 else "No Heart Disease")
    if prob is not None:
        print(f"Probabilities: No disease={prob[0]:.2f}, Disease={prob[1]:.2f}")
        
except Exception as e:
    logging.error(f"Error making prediction: {str(e)}")
    raise
