"""
Helper functions for data processing and model utilities
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any, List
import joblib
import os
from datetime import datetime

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_logging(log_file: str = "employee_analysis.log") -> None:
    """Set up logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


def save_model(model: Any, filepath: str) -> None:
    """Save trained model to file"""
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(model, filepath)
        logger.info(f"Model saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving model: {e}")
        raise


def load_model(filepath: str) -> Any:
    """Load trained model from file"""
    try:
        model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise


def create_timestamp() -> str:
    """Create timestamp string for file naming"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate that dataframe contains required columns"""
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        return False
    return True


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Get comprehensive data summary"""
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
    }
    return summary


def print_data_summary(summary: Dict[str, Any]) -> None:
    """Print formatted data summary"""
    print("=" * 50)
    print("DATA SUMMARY")
    print("=" * 50)
    print(f"Shape: {summary['shape']}")
    print(f"Memory Usage: {summary['memory_usage']:.2f} MB")
    print(f"Duplicate Rows: {summary['duplicate_rows']}")
    print(f"Numeric Columns: {len(summary['numeric_columns'])}")
    print(f"Categorical Columns: {len(summary['categorical_columns'])}")
    print("\nMissing Values:")
    for col, missing in summary['missing_values'].items():
        if missing > 0:
            print(f"  {col}: {missing}")
    print("=" * 50)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero"""
    try:
        return numerator / denominator if denominator != 0 else default
    except (TypeError, ZeroDivisionError):
        return default


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage string"""
    return f"{value * 100:.{decimals}f}%"


def get_feature_importance_df(importance_array: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
    """Create DataFrame from feature importance array"""
    return pd.DataFrame({
        'feature': feature_names,
        'importance': importance_array
    }).sort_values('importance', ascending=False)


def log_model_performance(model_name: str, metrics: Dict[str, float]) -> None:
    """Log model performance metrics"""
    logger.info(f"\n{model_name} Performance:")
    logger.info("-" * 30)
    for metric, value in metrics.items():
        if 'score' in metric.lower() or 'accuracy' in metric.lower():
            logger.info(f"{metric}: {format_percentage(value)}")
        else:
            logger.info(f"{metric}: {value:.4f}")
    logger.info("-" * 30)
