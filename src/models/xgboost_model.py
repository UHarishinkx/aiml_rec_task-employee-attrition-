"""
XGBoost implementation with comprehensive tuning and SHAP analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
import shap
import joblib
import logging
from typing import Tuple, Dict, Any, List
from src.utils.metrics import calculate_classification_metrics
from src.utils.helpers import save_model, load_model, log_model_performance

logger = logging.getLogger(__name__)


class XGBoostModel:
    """
    XGBoost implementation with comprehensive hyperparameter tuning and SHAP analysis
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize XGBoost model
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.training_time = 0
        self.results = {}
        self.explainer = None
        self.shap_values = None
        
    def train_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series,
                   use_hyperparameter_tuning: bool = True,
                   early_stopping_rounds: int = 50,
                   cv: int = 5) -> Dict[str, Any]:
        """
        Train XGBoost model with comprehensive hyperparameter tuning
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            use_hyperparameter_tuning: Whether to perform hyperparameter tuning
            early_stopping_rounds: Early stopping rounds
            cv: Number of cross-validation folds
        
        Returns:
            Dictionary with training results and metrics
        """
        import time
        start_time = time.time()
        
        # Default parameters
        default_params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': self.random_state,
            'n_jobs': -1
        }
        
        if use_hyperparameter_tuning:
            logger.info("Starting comprehensive hyperparameter tuning for XGBoost...")
            
            # Comprehensive parameter grid
            param_grid = {
                'n_estimators': [100, 200, 300, 500],
                'max_depth': [3, 4, 5, 6, 7, 8],
                'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5, 1.0],
                'reg_lambda': [0, 0.1, 0.5, 1.0]
            }
            
            # Use RandomizedSearchCV for efficiency
            xgb_model = xgb.XGBClassifier(random_state=self.random_state, n_jobs=-1)
            random_search = RandomizedSearchCV(
                xgb_model, param_grid, n_iter=100, cv=cv, 
                scoring='f1_weighted', n_jobs=-1, verbose=1, random_state=self.random_state
            )
            
            random_search.fit(X_train, y_train)
            self.model = random_search.best_estimator_
            self.best_params = random_search.best_params_
            best_cv_score = random_search.best_score_
            
            logger.info(f"Best parameters: {self.best_params}")
            logger.info(f"Best CV score: {best_cv_score:.4f}")
        else:
            # Use default parameters
            self.model = xgb.XGBClassifier(**default_params)
            self.model.fit(X_train, y_train)
            self.best_params = default_params
            best_cv_score = 0
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = calculate_classification_metrics(y_test, y_pred, y_pred_proba)
        
        # Training time
        self.training_time = time.time() - start_time
        
        # Log performance
        log_model_performance("XGBoost", metrics)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.model, X_train, y_train, cv=cv, scoring='f1_weighted')
        
        # Store results
        self.results = {
            'model': self.model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'best_params': self.best_params,
            'best_cv_score': best_cv_score,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_time': self.training_time
        }
        
        return self.results
    
    def setup_shap_explainer(self, X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
        """
        Setup SHAP explainer for model interpretability
        
        Args:
            X_train: Training features
            X_test: Test features
        """
        try:
            # Create SHAP explainer
            self.explainer = shap.TreeExplainer(self.model)
            
            # Calculate SHAP values for test set
            self.shap_values = self.explainer.shap_values(X_test)
            
            logger.info("SHAP explainer setup completed")
        except Exception as e:
            logger.error(f"Error setting up SHAP explainer: {e}")
            self.explainer = None
            self.shap_values = None
    
    def plot_feature_importance(self, feature_names: List[str], 
                               importance_type: str = 'weight', 
                               top_n: int = 15) -> plt.Figure:
        """
        Plot feature importance for XGBoost model
        
        Args:
            feature_names: List of feature names
            importance_type: Type of importance ('weight', 'gain', 'cover')
            top_n: Number of top features to display
        
        Returns:
            Matplotlib figure
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        # Get feature importance
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        
        # Convert to array format
        importance_array = np.array([importance.get(f'f{i}', 0) for i in range(len(feature_names))])
        
        # Get top N features
        indices = np.argsort(importance_array)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importance = importance_array[indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(range(len(top_features)), top_importance)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel(f'Feature Importance ({importance_type})')
        ax.set_title(f'XGBoost Feature Importance ({importance_type})')
        ax.invert_yaxis()
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                   f'{width:.1f}', ha='left', va='center')
        
        plt.tight_layout()
        return fig
    
    def plot_shap_summary(self, X_test: pd.DataFrame, feature_names: List[str], 
                         max_display: int = 15) -> plt.Figure:
        """
        Plot SHAP summary plot
        
        Args:
            X_test: Test features
            feature_names: List of feature names
            max_display: Maximum number of features to display
        
        Returns:
            Matplotlib figure
        """
        if self.explainer is None or self.shap_values is None:
            raise ValueError("SHAP explainer not setup. Call setup_shap_explainer first.")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(self.shap_values, X_test, feature_names=feature_names, 
                         max_display=max_display, show=False, ax=ax)
        ax.set_title('SHAP Summary Plot - XGBoost')
        
        plt.tight_layout()
        return fig
    
    def plot_shap_waterfall(self, X_test: pd.DataFrame, feature_names: List[str], 
                           instance_idx: int = 0) -> plt.Figure:
        """
        Plot SHAP waterfall plot for a specific instance
        
        Args:
            X_test: Test features
            feature_names: List of feature names
            instance_idx: Index of instance to explain
        
        Returns:
            Matplotlib figure
        """
        if self.explainer is None:
            raise ValueError("SHAP explainer not setup. Call setup_shap_explainer first.")
        
        # Get SHAP values for specific instance
        instance_shap_values = self.explainer.shap_values(X_test.iloc[[instance_idx]])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.waterfall_plot(self.explainer.expected_value, instance_shap_values[0], 
                           X_test.iloc[instance_idx], feature_names=feature_names, 
                           show=False, ax=ax)
        ax.set_title(f'SHAP Waterfall Plot - Instance {instance_idx}')
        
        plt.tight_layout()
        return fig
    
    def plot_shap_dependence(self, X_test: pd.DataFrame, feature_names: List[str], 
                           feature: str, interaction_feature: str = None) -> plt.Figure:
        """
        Plot SHAP dependence plot
        
        Args:
            X_test: Test features
            feature_names: List of feature names
            feature: Feature to plot dependence for
            interaction_feature: Feature to show interaction with
        
        Returns:
            Matplotlib figure
        """
        if self.explainer is None or self.shap_values is None:
            raise ValueError("SHAP explainer not setup. Call setup_shap_explainer first.")
        
        feature_idx = feature_names.index(feature)
        interaction_idx = feature_names.index(interaction_feature) if interaction_feature else None
        
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.dependence_plot(feature_idx, self.shap_values, X_test, 
                           feature_names=feature_names, 
                           interaction_index=interaction_idx, show=False, ax=ax)
        ax.set_title(f'SHAP Dependence Plot - {feature}')
        
        plt.tight_layout()
        return fig
    
    def plot_learning_curves(self, X: pd.DataFrame, y: pd.Series) -> plt.Figure:
        """
        Plot learning curves for XGBoost
        
        Args:
            X: Feature matrix
            y: Target variable
        
        Returns:
            Matplotlib figure
        """
        from sklearn.model_selection import learning_curve
        
        train_sizes, train_scores, val_scores = learning_curve(
            self.model, X, y, cv=5, scoring='f1_weighted', n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                       alpha=0.1, color='blue')
        ax.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                       alpha=0.1, color='red')
        
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('F1 Score')
        ax.set_title('Learning Curve - XGBoost')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_validation_curves(self, X: pd.DataFrame, y: pd.Series, 
                              param_name: str = 'n_estimators') -> plt.Figure:
        """
        Plot validation curves for hyperparameter analysis
        
        Args:
            X: Feature matrix
            y: Target variable
            param_name: Parameter to analyze
        
        Returns:
            Matplotlib figure
        """
        from sklearn.model_selection import validation_curve
        
        if param_name == 'n_estimators':
            param_range = [50, 100, 200, 300, 500, 1000]
        elif param_name == 'max_depth':
            param_range = [3, 4, 5, 6, 7, 8, 9, 10]
        elif param_name == 'learning_rate':
            param_range = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
        else:
            param_range = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
        
        train_scores, test_scores = validation_curve(
            self.model, X, y, param_name=param_name, param_range=param_range,
            cv=5, scoring='f1_weighted', n_jobs=-1
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(param_range, train_mean, 'o-', color='blue', label='Training Score')
        ax.fill_between(param_range, train_mean - train_std, train_mean + train_std, 
                       alpha=0.1, color='blue')
        ax.plot(param_range, test_mean, 'o-', color='red', label='Validation Score')
        ax.fill_between(param_range, test_mean - test_std, test_mean + test_std, 
                       alpha=0.1, color='red')
        
        ax.set_xlabel(param_name.replace('_', ' ').title())
        ax.set_ylabel('F1 Score')
        ax.set_title(f'Validation Curve - XGBoost ({param_name})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_roc_curve(self, y_test: pd.Series) -> plt.Figure:
        """
        Plot ROC curve for XGBoost model
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        y_pred_proba = self.results['probabilities']
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = self.results['metrics'].get('auc_roc', 0)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='blue', linewidth=2, label=f'XGBoost (AUC = {auc:.3f})')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve - XGBoost')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_precision_recall_curve(self, y_test: pd.Series) -> plt.Figure:
        """
        Plot Precision-Recall curve for XGBoost model
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        y_pred_proba = self.results['probabilities']
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='blue', linewidth=2, label='XGBoost')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve - XGBoost')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def get_feature_importance_df(self, feature_names: List[str], 
                                 importance_type: str = 'weight') -> pd.DataFrame:
        """
        Get feature importance as DataFrame
        
        Args:
            feature_names: List of feature names
            importance_type: Type of importance ('weight', 'gain', 'cover')
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        importance = self.model.get_booster().get_score(importance_type=importance_type)
        importance_array = np.array([importance.get(f'f{i}', 0) for i in range(len(feature_names))])
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_array
        }).sort_values('importance', ascending=False)
        
        return df
    
    def get_shap_values_df(self, X_test: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
        """
        Get SHAP values as DataFrame
        
        Args:
            X_test: Test features
            feature_names: List of feature names
        
        Returns:
            DataFrame with SHAP values
        """
        if self.shap_values is None:
            raise ValueError("SHAP values not calculated. Call setup_shap_explainer first.")
        
        shap_df = pd.DataFrame(self.shap_values, columns=feature_names)
        return shap_df
    
    def save_model(self, filepath: str = "models/xgboost_model.pkl") -> None:
        """
        Save trained model to file
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        save_model(self.model, filepath)
        logger.info("XGBoost model saved successfully")
    
    def load_model(self, filepath: str = "models/xgboost_model.pkl") -> None:
        """
        Load trained model from file
        
        Args:
            filepath: Path to load the model from
        """
        self.model = load_model(filepath)
        logger.info("XGBoost model loaded successfully")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using trained model
        
        Args:
            X: Feature matrix
        
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make probability predictions using trained model
        
        Args:
            X: Feature matrix
        
        Returns:
            Probability predictions array
        """
        if self.model is None:
            raise ValueError("No model trained yet")
        
        return self.model.predict_proba(X)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {"error": "No model trained yet"}
        
        return {
            'model_type': 'XGBoost',
            'best_params': self.best_params,
            'training_time': self.training_time,
            'feature_count': self.model.n_features_in_,
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'learning_rate': self.model.learning_rate,
            'has_shap': self.explainer is not None
        }
