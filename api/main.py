
FastAPI Application for Titanic Survival Prediction
Author: CODTECH Internship


from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from typing import Dict, Any, Optional

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="An API to predict passenger survival on the Titanic",
    version="1.0.0"
)

# Pydantic models for request/response
class PassengerData(BaseModel):
    pclass: int = Field(..., ge=1, le=3, description="Passenger class (1, 2, or 3)")
    sex: str = Field(..., description="Sex (male or female)")
    age: float = Field(..., ge=0, le=120, description="Age in years")
    sibsp: int = Field(default=0, ge=0, description="Number of siblings/spouses aboard")
    parch: int = Field(default=0, ge=0, description="Number of parents/children aboard")
    fare: float = Field(..., ge=0, description="Passenger fare")
    embarked: str = Field(default="S", description="Port of embarkation (C, Q, or S)")

class PredictionResponse(BaseModel):
    survived: int = Field(..., description="Predicted survival (0 or 1)")
    survival_probability: float = Field(..., description="Probability of survival")
    passenger_class: str = Field(..., description="Passenger class description")
    risk_factors: Dict[str, Any] = Field(..., description="Risk factor analysis")

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    preprocessor_loaded: bool

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_names = None
model_metadata = None

def load_model_artifacts():
    global model, preprocessor, feature_names, model_metadata

    models_dir = Path("models")

    try:
        # Load model
        model_path = models_dir / "model.pkl"
        if model_path.exists():
            model = joblib.load(model_path)
            logger.info("Model loaded successfully")
        else:
            logger.error(f"Model file not found: {model_path}")

        # Load preprocessor
        preprocessor_path = models_dir / "preprocessor.pkl"
        if preprocessor_path.exists():
            preprocessor = joblib.load(preprocessor_path)
            logger.info("Preprocessor loaded successfully")
        else:
            logger.error(f"Preprocessor file not found: {preprocessor_path}")

        # Load feature names
        feature_names_path = models_dir / "feature_names.pkl"
        if feature_names_path.exists():
            feature_names = joblib.load(feature_names_path)
            logger.info("Feature names loaded successfully")

        # Load model metadata
        metadata_path = models_dir / "model_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                model_metadata = json.load(f)
            logger.info("Model metadata loaded successfully")

    except Exception as e:
        logger.error(f"Error loading model artifacts: {e}")

# Load model artifacts on startup
@app.on_event("startup")
async def startup_event():
    load_model_artifacts()

@app.get("/", response_class=HTMLResponse)
async def root():
    # Simple HTML page for testing
    html_content = '''<html><body>
    <h1>Titanic Survival Prediction API</h1>
    <p>Use POST /predict to make predictions</p>
    <p>Use GET /health to check API health</p>
    <p>Use GET /model/info for model information</p>
    </body></html>'''
    return HTMLResponse(content=html_content)

@app.post("/predict", response_model=PredictionResponse)
async def predict_survival(passenger: PassengerData):

    if model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Convert passenger data to DataFrame
        passenger_df = pd.DataFrame([passenger.dict()])

        # Preprocess the data
        processed_data = preprocessor.transform(passenger_df)

        # Make prediction
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        survival_probability = prediction_proba[1]  # Probability of survival

        # Create passenger class description
        class_descriptions = {1: "First Class", 2: "Second Class", 3: "Third Class"}
        passenger_class = class_descriptions.get(passenger.pclass, "Unknown")

        # Analyze risk factors
        risk_factors = analyze_risk_factors(passenger)

        return PredictionResponse(
            survived=int(prediction),
            survival_probability=float(survival_probability),
            passenger_class=passenger_class,
            risk_factors=risk_factors
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

def analyze_risk_factors(passenger: PassengerData) -> Dict[str, Any]:
    factors = {}

    # Sex factor
    factors["Sex"] = "Higher survival chance (female)" if passenger.sex == "female" else "Lower survival chance (male)"

    # Class factor
    if passenger.pclass == 1:
        factors["Class"] = "First class - higher survival chance"
    elif passenger.pclass == 2:
        factors["Class"] = "Second class - moderate survival chance"
    else:
        factors["Class"] = "Third class - lower survival chance"

    # Age factor
    if passenger.age < 16:
        factors["Age"] = "Child - higher survival priority"
    elif passenger.age > 60:
        factors["Age"] = "Senior - may have mobility challenges"
    else:
        factors["Age"] = "Adult - moderate survival chance"

    # Family factor
    family_size = passenger.sibsp + passenger.parch
    if family_size == 0:
        factors["Family"] = "Traveling alone - mixed survival impact"
    elif family_size <= 3:
        factors["Family"] = "Small family - positive survival impact"
    else:
        factors["Family"] = "Large family - may complicate evacuation"

    # Fare factor
    if passenger.fare > 50:
        factors["Fare"] = "High fare - likely better cabin location"
    elif passenger.fare < 10:
        factors["Fare"] = "Low fare - likely lower deck location"
    else:
        factors["Fare"] = "Moderate fare - average cabin location"

    return factors

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy" if (model is not None and preprocessor is not None) else "unhealthy",
        model_loaded=model is not None,
        preprocessor_loaded=preprocessor is not None
    )

@app.get("/model/info")
async def model_info():
    if model_metadata is None:
        raise HTTPException(status_code=503, detail="Model metadata not available")

    return {
        "model_metadata": model_metadata,
        "feature_count": len(feature_names) if feature_names else 0,
        "model_type": str(type(model).__name__) if model else None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
