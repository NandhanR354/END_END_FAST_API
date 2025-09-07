"""
Data Collection Module for Titanic Dataset
Author: CODTECH Internship
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import seaborn as sns

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def collect_titanic_data():
    """Collect Titanic dataset"""
    logger = setup_logging()

    try:
        # Try to load from seaborn datasets
        df = sns.load_dataset('titanic')
        logger.info("Loaded Titanic dataset from seaborn")

    except Exception as e:
        logger.warning(f"Could not load from seaborn: {e}")

        # Create sample Titanic data if seaborn fails
        logger.info("Creating sample Titanic dataset")
        np.random.seed(42)
        n_samples = 891

        data = {
            'survived': np.random.choice([0, 1], n_samples, p=[0.616, 0.384]),
            'pclass': np.random.choice([1, 2, 3], n_samples, p=[0.24, 0.21, 0.55]),
            'sex': np.random.choice(['male', 'female'], n_samples, p=[0.647, 0.353]),
            'age': np.random.normal(29.7, 14.5, n_samples),
            'sibsp': np.random.poisson(0.52, n_samples),
            'parch': np.random.poisson(0.38, n_samples),
            'fare': np.random.lognormal(2.5, 1.2, n_samples),
            'embarked': np.random.choice(['C', 'Q', 'S'], n_samples, p=[0.188, 0.087, 0.725])
        }

        df = pd.DataFrame(data)

        # Add some missing values to simulate real data
        missing_age_idx = np.random.choice(n_samples, size=177, replace=False)
        df.loc[missing_age_idx, 'age'] = np.nan

        missing_embarked_idx = np.random.choice(n_samples, size=2, replace=False)
        df.loc[missing_embarked_idx, 'embarked'] = np.nan

        # Ensure age is positive
        df['age'] = np.abs(df['age'])
        df.loc[df['age'] > 80, 'age'] = 80  # Cap age at 80

        # Ensure fare is positive
        df['fare'] = np.abs(df['fare'])

    # Save raw data
    raw_data_dir = Path('data/raw')
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    raw_data_path = raw_data_dir / 'titanic.csv'
    df.to_csv(raw_data_path, index=False)

    logger.info(f"Raw data saved to: {raw_data_path}")
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")

    # Basic data exploration
    logger.info("\nBasic Statistics:")
    logger.info(f"Survival rate: {df['survived'].mean():.3f}")
    logger.info(f"Missing values:\n{df.isnull().sum()}")

    return df

def main():
    """Main data collection function"""
    df = collect_titanic_data()
    print(f"Data collection completed. Shape: {df.shape}")

if __name__ == "__main__":
    main()
