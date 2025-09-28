"""
Comprehensive metrics calculation for model evaluation
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from typing import Dict, Tuple, Any
import logging

logger = logging.getLogger(__name__)


def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                  y_pred_proba: np.ndarray = None) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (optional)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    
    # Add AUC if probabilities are provided
    if y_pred_proba is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        except ValueError:
            logger.warning("Could not calculate AUC-ROC")
            metrics['auc_roc'] = 0.0
    
    return metrics


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metrics
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2_score': r2
    }


def get_confusion_matrix_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate detailed confusion matrix metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Dictionary of confusion matrix metrics
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # For binary classification
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        
        return {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp),
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
            'precision_positive': tp / (tp + fp) if (tp + fp) > 0 else 0,
            'precision_negative': tn / (tn + fn) if (tn + fn) > 0 else 0
        }
    else:
        # For multiclass, return basic metrics
        return {
            'confusion_matrix': cm.tolist()
        }


def calculate_model_comparison_metrics(models_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Create comparison DataFrame for multiple models
    
    Args:
        models_results: Dictionary with model names as keys and metrics as values
    
    Returns:
        DataFrame with model comparison
    """
    comparison_data = []
    
    for model_name, metrics in models_results.items():
        row = {'Model': model_name}
        row.update(metrics)
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


def calculate_feature_importance_metrics(importance_scores: np.ndarray, 
                                       feature_names: list) -> pd.DataFrame:
    """
    Calculate feature importance metrics and rankings
    
    Args:
        importance_scores: Feature importance scores
        feature_names: List of feature names
    
    Returns:
        DataFrame with feature importance analysis
    """
    # Normalize importance scores
    normalized_scores = importance_scores / np.sum(importance_scores)
    
    # Create DataFrame
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance_scores,
        'normalized_importance': normalized_scores,
        'rank': range(1, len(feature_names) + 1)
    })
    
    # Sort by importance
    df = df.sort_values('importance', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    
    # Calculate cumulative importance
    df['cumulative_importance'] = df['normalized_importance'].cumsum()
    
    return df


def calculate_statistical_significance(y_true: np.ndarray, 
                                     model1_pred: np.ndarray, 
                                     model2_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate statistical significance between two models using McNemar's test
    
    Args:
        y_true: True labels
        model1_pred: Predictions from model 1
        model2_pred: Predictions from model 2
    
    Returns:
        Dictionary with statistical test results
    """
    from scipy.stats import mcnemar
    
    # Create contingency table
    correct1 = (y_true == model1_pred).astype(int)
    correct2 = (y_true == model2_pred).astype(int)
    
    # Count agreements and disagreements
    both_correct = np.sum((correct1 == 1) & (correct2 == 1))
    both_wrong = np.sum((correct1 == 0) & (correct2 == 0))
    model1_correct_model2_wrong = np.sum((correct1 == 1) & (correct2 == 0))
    model1_wrong_model2_correct = np.sum((correct1 == 0) & (correct2 == 1))
    
    # McNemar's test
    contingency_table = np.array([
        [both_correct, model1_correct_model2_wrong],
        [model1_wrong_model2_correct, both_wrong]
    ])
    
    try:
        result = mcnemar(contingency_table, exact=True)
        return {
            'mcnemar_statistic': result.statistic,
            'mcnemar_pvalue': result.pvalue,
            'is_significant': result.pvalue < 0.05,
            'contingency_table': contingency_table.tolist()
        }
    except Exception as e:
        logger.warning(f"Could not perform McNemar's test: {e}")
        return {
            'mcnemar_statistic': np.nan,
            'mcnemar_pvalue': np.nan,
            'is_significant': False,
            'contingency_table': contingency_table.tolist()
        }


def print_metrics_summary(metrics: Dict[str, float], model_name: str = "Model") -> None:
    """
    Print formatted metrics summary
    
    Args:
        metrics: Dictionary of metrics
        model_name: Name of the model
    """
    print(f"\n{model_name} Performance Summary")
    print("=" * 40)
    
    for metric, value in metrics.items():
        if 'score' in metric.lower() or 'accuracy' in metric.lower():
            print(f"{metric.replace('_', ' ').title()}: {value:.4f} ({value*100:.2f}%)")
        else:
            print(f"{metric.replace('_', ' ').title()}: {value:.4f}")
    
    print("=" * 40)
