"""
Random Forest implementation for both classification and regression
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV, validation_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.tree import plot_tree
import joblib
import logging
from typing import Tuple, Dict, Any, List
from src.utils.metrics import calculate_classification_metrics, calculate_regression_metrics
from src.utils.helpers import save_model, load_model, log_model_performance

logger = logging.getLogger(__name__)


class RandomForestModel:
    """
    Random Forest implementation for classification and regression tasks
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize Random Forest model
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.classifier = None
        self.regressor = None
        self.feature_importance_classifier = None
        self.feature_importance_regressor = None
        self.training_time = {}
        
    def train_classifier(self, X_train: pd.DataFrame, y_train: pd.Series, 
                        X_test: pd.DataFrame, y_test: pd.Series,
                        param_grid: Dict[str, List] = None, cv: int = 5) -> Dict[str, Any]:
        """
        Train Random Forest classifier for attrition prediction
        
        Args:
            X_train: Training features
            y_train: Training target (attrition)
            X_test: Test features
            y_test: Test target (attrition)
            param_grid: Parameter grid for hyperparameter tuning
            cv: Number of cross-validation folds
        
        Returns:
            Dictionary with training results and metrics
        """
        import time
        start_time = time.time()
        
        # Default parameters
        default_params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': self.random_state,
            'n_jobs': -1
        }
        
        # Hyperparameter tuning if param_grid provided
        if param_grid is not None:
            logger.info("Starting hyperparameter tuning for Random Forest Classifier...")
            rf = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=cv, scoring='f1_weighted', 
                n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            self.classifier = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            # Use default parameters
            self.classifier = RandomForestClassifier(**default_params)
            self.classifier.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.classifier.predict(X_test)
        y_pred_proba = self.classifier.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = calculate_classification_metrics(y_test, y_pred, y_pred_proba)
        
        # Feature importance
        self.feature_importance_classifier = self.classifier.feature_importances_
        
        # Training time
        self.training_time['classifier'] = time.time() - start_time
        
        # Log performance
        log_model_performance("Random Forest Classifier", metrics)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.classifier, X_train, y_train, cv=cv, scoring='f1_weighted')
        
        results = {
            'model': self.classifier,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'feature_importance': self.feature_importance_classifier,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_time': self.training_time['classifier']
        }
        
        return results
    
    def train_regressor(self, X_train: pd.DataFrame, y_train: pd.Series,
                       X_test: pd.DataFrame, y_test: pd.Series,
                       param_grid: Dict[str, List] = None, cv: int = 5) -> Dict[str, Any]:
        """
        Train Random Forest regressor for performance rating prediction
        
        Args:
            X_train: Training features
            y_train: Training target (performance rating)
            X_test: Test features
            y_test: Test target (performance rating)
            param_grid: Parameter grid for hyperparameter tuning
            cv: Number of cross-validation folds
        
        Returns:
            Dictionary with training results and metrics
        """
        import time
        start_time = time.time()
        
        # Default parameters
        default_params = {
            'n_estimators': 100,
            'max_depth': None,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': self.random_state,
            'n_jobs': -1
        }
        
        # Hyperparameter tuning if param_grid provided
        if param_grid is not None:
            logger.info("Starting hyperparameter tuning for Random Forest Regressor...")
            rf = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            grid_search = GridSearchCV(
                rf, param_grid, cv=cv, scoring='r2', 
                n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            self.regressor = grid_search.best_estimator_
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        else:
            # Use default parameters
            self.regressor = RandomForestRegressor(**default_params)
            self.regressor.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.regressor.predict(X_test)
        
        # Calculate metrics
        metrics = calculate_regression_metrics(y_test, y_pred)
        
        # Feature importance
        self.feature_importance_regressor = self.regressor.feature_importances_
        
        # Training time
        self.training_time['regressor'] = time.time() - start_time
        
        # Log performance
        log_model_performance("Random Forest Regressor", metrics)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.regressor, X_train, y_train, cv=cv, scoring='r2')
        
        results = {
            'model': self.regressor,
            'metrics': metrics,
            'predictions': y_pred,
            'feature_importance': self.feature_importance_regressor,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_time': self.training_time['regressor']
        }
        
        return results
    
    def plot_feature_importance(self, feature_names: List[str], 
                               task: str = 'classification', 
                               top_n: int = 15) -> plt.Figure:
        """
        Plot feature importance for Random Forest model
        
        Args:
            feature_names: List of feature names
            task: 'classification' or 'regression'
            top_n: Number of top features to display
        
        Returns:
            Matplotlib figure
        """
        if task == 'classification':
            importance = self.feature_importance_classifier
            title = "Random Forest Classifier - Feature Importance"
        else:
            importance = self.feature_importance_regressor
            title = "Random Forest Regressor - Feature Importance"
        
        if importance is None:
            raise ValueError(f"No {task} model trained yet")
        
        # Get top N features
        indices = np.argsort(importance)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importance = importance[indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        bars = ax.barh(range(len(top_features)), top_importance)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel('Feature Importance')
        ax.set_title(title)
        ax.invert_yaxis()
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                   f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        return fig
    
    def plot_validation_curves(self, X: pd.DataFrame, y: pd.Series, 
                              task: str = 'classification') -> plt.Figure:
        """
        Plot validation curves for hyperparameter tuning
        
        Args:
            X: Feature matrix
            y: Target variable
            task: 'classification' or 'regression'
        
        Returns:
            Matplotlib figure
        """
        if task == 'classification':
            model = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
            param_name = 'n_estimators'
            param_range = [10, 50, 100, 200, 300, 500]
            scoring = 'f1_weighted'
        else:
            model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            param_name = 'n_estimators'
            param_range = [10, 50, 100, 200, 300, 500]
            scoring = 'r2'
        
        train_scores, test_scores = validation_curve(
            model, X, y, param_name=param_name, param_range=param_range,
            cv=5, scoring=scoring, n_jobs=-1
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
        
        ax.set_xlabel('Number of Estimators')
        ax.set_ylabel(f'Score ({scoring})')
        ax.set_title(f'Validation Curve - Random Forest {task.title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_learning_curves(self, X: pd.DataFrame, y: pd.Series, 
                            task: str = 'classification') -> plt.Figure:
        """
        Plot learning curves to analyze model performance vs training size
        
        Args:
            X: Feature matrix
            y: Target variable
            task: 'classification' or 'regression'
        
        Returns:
            Matplotlib figure
        """
        from sklearn.model_selection import learning_curve
        
        if task == 'classification':
            model = RandomForestClassifier(random_state=self.random_state, n_jobs=-1)
            scoring = 'f1_weighted'
        else:
            model = RandomForestRegressor(random_state=self.random_state, n_jobs=-1)
            scoring = 'r2'
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, scoring=scoring, n_jobs=-1,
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
        ax.set_ylabel(f'Score ({scoring})')
        ax.set_title(f'Learning Curve - Random Forest {task.title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_decision_tree(self, feature_names: List[str], 
                          max_depth: int = 3) -> plt.Figure:
        """
        Plot a sample decision tree from the Random Forest
        
        Args:
            feature_names: List of feature names
            max_depth: Maximum depth to display
        
        Returns:
            Matplotlib figure
        """
        if self.classifier is None:
            raise ValueError("No classifier trained yet")
        
        # Get the first tree from the forest
        tree = self.classifier.estimators_[0]
        
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(tree, feature_names=feature_names, max_depth=max_depth, 
                 filled=True, rounded=True, ax=ax)
        ax.set_title(f"Sample Decision Tree (Max Depth: {max_depth})")
        
        plt.tight_layout()
        return fig
    
    def get_feature_importance_df(self, feature_names: List[str], 
                                 task: str = 'classification') -> pd.DataFrame:
        """
        Get feature importance as DataFrame
        
        Args:
            feature_names: List of feature names
            task: 'classification' or 'regression'
        
        Returns:
            DataFrame with feature importance
        """
        if task == 'classification':
            importance = self.feature_importance_classifier
        else:
            importance = self.feature_importance_regressor
        
        if importance is None:
            raise ValueError(f"No {task} model trained yet")
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return df
    
    def save_models(self, filepath_prefix: str = "models/random_forest") -> None:
        """
        Save trained models to files
        
        Args:
            filepath_prefix: Prefix for model file paths
        """
        if self.classifier is not None:
            save_model(self.classifier, f"{filepath_prefix}_classifier.pkl")
        
        if self.regressor is not None:
            save_model(self.regressor, f"{filepath_prefix}_regressor.pkl")
        
        logger.info("Random Forest models saved successfully")
    
    def load_models(self, filepath_prefix: str = "models/random_forest") -> None:
        """
        Load trained models from files
        
        Args:
            filepath_prefix: Prefix for model file paths
        """
        try:
            self.classifier = load_model(f"{filepath_prefix}_classifier.pkl")
            logger.info("Random Forest classifier loaded")
        except FileNotFoundError:
            logger.warning("Random Forest classifier file not found")
        
        try:
            self.regressor = load_model(f"{filepath_prefix}_regressor.pkl")
            logger.info("Random Forest regressor loaded")
        except FileNotFoundError:
            logger.warning("Random Forest regressor file not found")
    
    def predict(self, X: pd.DataFrame, task: str = 'classification') -> np.ndarray:
        """
        Make predictions using trained model
        
        Args:
            X: Feature matrix
            task: 'classification' or 'regression'
        
        Returns:
            Predictions array
        """
        if task == 'classification':
            if self.classifier is None:
                raise ValueError("No classifier trained yet")
            return self.classifier.predict(X)
        else:
            if self.regressor is None:
                raise ValueError("No regressor trained yet")
            return self.regressor.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make probability predictions using trained classifier
        
        Args:
            X: Feature matrix
        
        Returns:
            Probability predictions array
        """
        if self.classifier is None:
            raise ValueError("No classifier trained yet")
        return self.classifier.predict_proba(X)
