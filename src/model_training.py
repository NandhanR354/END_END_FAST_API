"""
Model Training Module
Author: CODTECH Internship
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import joblib
import logging
import json

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

class TitanicModelTrainer:
    """Titanic survival prediction model trainer"""

    def __init__(self):
        self.logger = setup_logging()
        self.models = {
            'random_forest': RandomForestClassifier(
                n_estimators=100, 
                random_state=42, 
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'logistic_regression': LogisticRegression(
                random_state=42,
                max_iter=1000
            )
        }
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0

    def load_data(self):
        """Load preprocessed training data"""
        self.logger.info("Loading preprocessed data...")

        data_dir = Path('data/processed')

        # Check if processed data exists
        required_files = ['X_train.csv', 'X_test.csv', 'y_train.csv', 'y_test.csv']
        for file in required_files:
            if not (data_dir / file).exists():
                self.logger.error(f"Required file not found: {data_dir / file}")
                self.logger.info("Please run preprocessing.py first")
                return None, None, None, None

        # Load data
        X_train = pd.read_csv(data_dir / 'X_train.csv')
        X_test = pd.read_csv(data_dir / 'X_test.csv')
        y_train = pd.read_csv(data_dir / 'y_train.csv').values.ravel()
        y_test = pd.read_csv(data_dir / 'y_test.csv').values.ravel()

        self.logger.info(f"Training data shape: {X_train.shape}")
        self.logger.info(f"Test data shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def train_models(self, X_train, y_train):
        """Train multiple models and select the best one"""
        self.logger.info("Training models...")

        trained_models = {}

        for name, model in self.models.items():
            self.logger.info(f"Training {name}...")

            # Train model
            model.fit(X_train, y_train)

            # Evaluate on training data
            train_pred = model.predict(X_train)
            train_score = accuracy_score(y_train, train_pred)

            trained_models[name] = {
                'model': model,
                'train_accuracy': train_score
            }

            self.logger.info(f"{name} training accuracy: {train_score:.4f}")

        return trained_models

    def evaluate_models(self, trained_models, X_test, y_test):
        """Evaluate all trained models and select the best one"""
        self.logger.info("Evaluating models...")

        model_results = {}

        for name, model_info in trained_models.items():
            model = model_info['model']

            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            model_results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'predictions': y_pred,
                'prediction_probabilities': y_pred_proba
            }

            self.logger.info(f"{name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")

            # Track best model
            if accuracy > self.best_score:
                self.best_score = accuracy
                self.best_model = model
                self.best_model_name = name

        self.logger.info(f"Best model: {self.best_model_name} (Accuracy: {self.best_score:.4f})")

        return model_results

    def generate_detailed_report(self, model_results, y_test):
        """Generate detailed evaluation report"""
        self.logger.info("Generating detailed report...")

        best_result = model_results[self.best_model_name]
        y_pred = best_result['predictions']

        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)

        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred).tolist()

        # Feature importance (if available)
        feature_importance = None
        if hasattr(self.best_model, 'feature_importances_'):
            # Load feature names
            feature_names = joblib.load('models/feature_names.pkl')
            feature_importance = dict(zip(
                feature_names, 
                self.best_model.feature_importances_.tolist()
            ))
            # Sort by importance
            feature_importance = dict(sorted(
                feature_importance.items(), 
                key=lambda x: x[1], 
                reverse=True
            ))

        # Compile report
        report = {
            'best_model': self.best_model_name,
            'model_performance': {
                name: {
                    'accuracy': float(result['accuracy']),
                    'precision': float(result['precision']),
                    'recall': float(result['recall']),
                    'f1_score': float(result['f1_score'])
                }
                for name, result in model_results.items()
            },
            'detailed_classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'feature_importance': feature_importance
        }

        return report

    def save_model_and_report(self, report):
        """Save the best model and evaluation report"""
        models_dir = Path('models')
        models_dir.mkdir(parents=True, exist_ok=True)

        # Save best model
        model_path = models_dir / 'model.pkl'
        joblib.dump(self.best_model, model_path)
        self.logger.info(f"Best model saved: {model_path}")

        # Save evaluation report
        report_path = models_dir / 'evaluation_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        self.logger.info(f"Evaluation report saved: {report_path}")

        # Save model metadata
        metadata = {
            'model_type': self.best_model_name,
            'model_class': str(type(self.best_model).__name__),
            'accuracy': self.best_score,
            'timestamp': pd.Timestamp.now().isoformat()
        }

        metadata_path = models_dir / 'model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        self.logger.info(f"Model metadata saved: {metadata_path}")

def train_titanic_model():
    """Main model training function"""
    logger = setup_logging()

    # Initialize trainer
    trainer = TitanicModelTrainer()

    # Load data
    X_train, X_test, y_train, y_test = trainer.load_data()
    if X_train is None:
        return False

    # Train models
    trained_models = trainer.train_models(X_train, y_train)

    # Evaluate models
    model_results = trainer.evaluate_models(trained_models, X_test, y_test)

    # Generate report
    report = trainer.generate_detailed_report(model_results, y_test)

    # Save everything
    trainer.save_model_and_report(report)

    logger.info("Model training completed successfully!")
    return True

def main():
    """Main function"""
    success = train_titanic_model()
    if success:
        print("Model training completed successfully!")
        print("Check the 'models/' directory for saved artifacts.")
    else:
        print("Model training failed!")

if __name__ == "__main__":
    main()
