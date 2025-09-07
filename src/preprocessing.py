"""
Data Preprocessing Module
Author: CODTECH Internship
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import joblib
import logging

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

class TitanicPreprocessor:
    """Titanic data preprocessor"""

    def __init__(self):
        self.logger = setup_logging()
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.age_imputer = SimpleImputer(strategy='median')
        self.embarked_imputer = SimpleImputer(strategy='most_frequent')
        self.feature_names = None

    def fit_transform(self, df):
        """Fit preprocessors and transform data"""
        self.logger.info("Starting preprocessing...")

        # Make a copy
        data = df.copy()

        # Handle missing values
        data = self._handle_missing_values(data)

        # Feature engineering
        data = self._feature_engineering(data)

        # Encode categorical variables
        data = self._encode_categorical_variables(data)

        # Scale numerical features
        data = self._scale_features(data)

        # Store feature names
        self.feature_names = [col for col in data.columns if col != 'survived']

        self.logger.info(f"Preprocessing completed. Final shape: {data.shape}")
        return data

    def transform(self, df):
        """Transform new data using fitted preprocessors"""
        data = df.copy()

        # Apply same transformations (without fitting)
        data = self._handle_missing_values(data, fit=False)
        data = self._feature_engineering(data)
        data = self._encode_categorical_variables(data, fit=False)
        data = self._scale_features(data, fit=False)

        # Ensure same columns as training data
        for col in self.feature_names:
            if col not in data.columns:
                data[col] = 0

        return data[self.feature_names]

    def _handle_missing_values(self, data, fit=True):
        """Handle missing values"""
        self.logger.info("Handling missing values...")

        # Age imputation
        if fit:
            data['age'] = self.age_imputer.fit_transform(data[['age']]).ravel()
        else:
            data['age'] = self.age_imputer.transform(data[['age']]).ravel()

        # Embarked imputation
        if 'embarked' in data.columns:
            if fit:
                data['embarked'] = self.embarked_imputer.fit_transform(data[['embarked']]).ravel()
            else:
                data['embarked'] = self.embarked_imputer.transform(data[['embarked']]).ravel()

        return data

    def _feature_engineering(self, data):
        """Create new features"""
        self.logger.info("Creating new features...")

        # Family size
        data['family_size'] = data['sibsp'] + data['parch'] + 1

        # Is alone
        data['is_alone'] = (data['family_size'] == 1).astype(int)

        # Age groups
        data['age_group'] = pd.cut(
            data['age'], 
            bins=[0, 12, 18, 35, 60, 100], 
            labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior']
        )

        # Fare per person
        data['fare_per_person'] = data['fare'] / data['family_size']

        # Title extraction from name (if available)
        if 'name' in data.columns:
            data['title'] = data['name'].str.extract(' ([A-Za-z]+)\.', expand=False)
            # Group rare titles
            title_mapping = {
                'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs', 'Master': 'Master'
            }
            data['title'] = data['title'].map(title_mapping).fillna('Other')
        else:
            # Create dummy title based on sex and age
            data['title'] = 'Mr'
            data.loc[(data['sex'] == 'female') & (data['age'] < 18), 'title'] = 'Miss'
            data.loc[(data['sex'] == 'female') & (data['age'] >= 18), 'title'] = 'Mrs'
            data.loc[(data['sex'] == 'male') & (data['age'] < 18), 'title'] = 'Master'

        return data

    def _encode_categorical_variables(self, data, fit=True):
        """Encode categorical variables"""
        self.logger.info("Encoding categorical variables...")

        categorical_cols = ['sex', 'embarked', 'age_group', 'title']

        for col in categorical_cols:
            if col in data.columns:
                if fit:
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen labels
                        labels = data[col].astype(str)
                        for label in labels.unique():
                            if label not in self.label_encoders[col].classes_:
                                # Add new label to encoder
                                new_classes = np.append(self.label_encoders[col].classes_, label)
                                self.label_encoders[col].classes_ = new_classes
                        data[col] = self.label_encoders[col].transform(labels)

        return data

    def _scale_features(self, data, fit=True):
        """Scale numerical features"""
        self.logger.info("Scaling numerical features...")

        numerical_cols = ['age', 'fare', 'family_size', 'fare_per_person']
        existing_numerical_cols = [col for col in numerical_cols if col in data.columns]

        if existing_numerical_cols:
            if fit:
                data[existing_numerical_cols] = self.scaler.fit_transform(data[existing_numerical_cols])
            else:
                data[existing_numerical_cols] = self.scaler.transform(data[existing_numerical_cols])

        return data

def preprocess_data():
    """Main preprocessing function"""
    logger = setup_logging()

    # Load raw data
    raw_data_path = Path('data/raw/titanic.csv')
    if not raw_data_path.exists():
        logger.error(f"Raw data not found: {raw_data_path}")
        logger.info("Please run data_collection.py first")
        return None

    df = pd.read_csv(raw_data_path)
    logger.info(f"Loaded raw data. Shape: {df.shape}")

    # Initialize preprocessor
    preprocessor = TitanicPreprocessor()

    # Preprocess data
    processed_data = preprocessor.fit_transform(df)

    # Split features and target
    if 'survived' in processed_data.columns:
        X = processed_data.drop('survived', axis=1)
        y = processed_data['survived']

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        logger.info(f"Training set: {X_train.shape}")
        logger.info(f"Test set: {X_test.shape}")

        # Save processed data
        processed_data_dir = Path('data/processed')
        processed_data_dir.mkdir(parents=True, exist_ok=True)

        X_train.to_csv(processed_data_dir / 'X_train.csv', index=False)
        X_test.to_csv(processed_data_dir / 'X_test.csv', index=False)
        y_train.to_csv(processed_data_dir / 'y_train.csv', index=False)
        y_test.to_csv(processed_data_dir / 'y_test.csv', index=False)

    else:
        X = processed_data
        logger.info("No target column found, saving features only")
        processed_data_dir = Path('data/processed')
        processed_data_dir.mkdir(parents=True, exist_ok=True)
        X.to_csv(processed_data_dir / 'features.csv', index=False)

    # Save preprocessor
    models_dir = Path('models')
    models_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, models_dir / 'preprocessor.pkl')
    joblib.dump(preprocessor.feature_names, models_dir / 'feature_names.pkl')

    logger.info("Preprocessing completed and saved")

    return processed_data

def main():
    """Main function"""
    processed_data = preprocess_data()
    if processed_data is not None:
        print("Preprocessing completed successfully!")
    else:
        print("Preprocessing failed!")

if __name__ == "__main__":
    main()
