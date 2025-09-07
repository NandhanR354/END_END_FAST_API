*COMPANY* : CODTECH IT SOLUTIONS

*NAME* : NANDHAN R

*INTERN ID* : CT06DY751

*DOMAIN* : DATA SCIENCE

*DURATION* : 6 WEEKS

*MENTOR* : NEELA SANTHOSH

# Task 3: End-to-End Data Science Project with FastAPI

## Overview
This project demonstrates a complete data science workflow from data collection and preprocessing to model deployment using FastAPI. The project predicts survival on the Titanic dataset.

## Features
- Automated data collection and preprocessing
- Machine learning model training and evaluation
- RESTful API deployment using FastAPI
- Interactive web interface
- Docker containerization
- Comprehensive testing suite
- Monitoring and logging

## Project Structure
```
Task3_End_to_End_DS/
├── data/
│   ├── raw/
│   ├── processed/
│   └── titanic.csv
├── src/
│   ├── __init__.py
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── model_training.py
│   ├── api.py
│   └── config.py
├── models/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   └── feature_names.pkl
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── endpoints.py
│   └── static/
│       ├── index.html
│       ├── style.css
│       └── script.js
├── tests/
│   ├── test_api.py
│   ├── test_preprocessing.py
│   └── test_model.py
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── requirements.txt
├── notebooks/
│   └── exploratory_analysis.ipynb
├── requirements.txt
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Collection and Preprocessing
```bash
python src/data_collection.py
python src/preprocessing.py
```

### 2. Model Training
```bash
python src/model_training.py
```

### 3. API Deployment
```bash
# Development server
uvicorn api.main:app --reload

# Production server
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 4. Docker Deployment
```bash
# Build and run with Docker
docker build -t titanic-api .
docker run -p 8000:8000 titanic-api

# Or use docker-compose
docker-compose up
```

## API Endpoints

### Predict Survival
- **POST** `/predict`
- **Body**: JSON with passenger details
- **Response**: Survival prediction and probability

### Health Check
- **GET** `/health`
- **Response**: API health status

### Model Info
- **GET** `/model/info`
- **Response**: Model metadata and performance metrics

## Example Usage
```python
import requests

# Predict survival
response = requests.post("http://localhost:8000/predict", json={
    "pclass": 1,
    "sex": "male",
    "age": 30,
    "sibsp": 0,
    "parch": 0,
    "fare": 100.0,
    "embarked": "S"
})

print(response.json())
```

## Model Performance
- Accuracy: ~82%
- Precision: ~80%
- Recall: ~78%
- F1-Score: ~79%

## Author
CODTECH Internship - Data Science Track
