"""
Support Vector Machine implementation with multiple kernels
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.preprocessing import StandardScaler
import joblib
import logging
from typing import Tuple, Dict, Any, List
from src.utils.metrics import calculate_classification_metrics
from src.utils.helpers import save_model, load_model, log_model_performance

logger = logging.getLogger(__name__)


class SVMModel:
    """
    Support Vector Machine implementation with multiple kernels and hyperparameter tuning
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize SVM model
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.scaler = StandardScaler()
        self.training_time = {}
        self.results = {}
        
    def train_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                    X_test: pd.DataFrame, y_test: pd.Series,
                    kernels: List[str] = ['linear', 'poly', 'rbf'],
                    use_grid_search: bool = True) -> Dict[str, Dict[str, Any]]:
        """
        Train SVM models with different kernels
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
            kernels: List of kernels to use
            use_grid_search: Whether to use grid search for hyperparameter tuning
        
        Returns:
            Dictionary with results for each kernel
        """
        import time
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Parameter grids for each kernel
        param_grids = {
            'linear': {
                'C': [0.1, 1, 10, 100],
                'class_weight': [None, 'balanced']
            },
            'poly': {
                'C': [0.1, 1, 10, 100],
                'degree': [2, 3, 4],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'class_weight': [None, 'balanced']
            },
            'rbf': {
                'C': [0.1, 1, 10, 100, 1000],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10],
                'class_weight': [None, 'balanced']
            }
        }
        
        for kernel in kernels:
            logger.info(f"Training SVM with {kernel} kernel...")
            start_time = time.time()
            
            # Create SVM model
            svm = SVC(kernel=kernel, random_state=self.random_state, probability=True)
            
            if use_grid_search:
                # Use GridSearchCV for hyperparameter tuning
                grid_search = GridSearchCV(
                    svm, param_grids[kernel], cv=5, scoring='f1_weighted',
                    n_jobs=-1, verbose=1
                )
                grid_search.fit(X_train_scaled, y_train)
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_
                best_score = grid_search.best_score_
                
                logger.info(f"Best parameters for {kernel}: {best_params}")
                logger.info(f"Best CV score for {kernel}: {best_score:.4f}")
            else:
                # Use default parameters
                best_model = svm
                best_model.fit(X_train_scaled, y_train)
                best_params = {}
                best_score = 0
            
            # Make predictions
            y_pred = best_model.predict(X_test_scaled)
            y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
            
            # Calculate metrics
            metrics = calculate_classification_metrics(y_test, y_pred, y_pred_proba)
            
            # Training time
            training_time = time.time() - start_time
            self.training_time[kernel] = training_time
            
            # Store results
            self.models[kernel] = best_model
            self.results[kernel] = {
                'model': best_model,
                'metrics': metrics,
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'best_params': best_params,
                'best_cv_score': best_score,
                'training_time': training_time
            }
            
            # Log performance
            log_model_performance(f"SVM ({kernel})", metrics)
        
        return self.results
    
    def compare_kernels(self) -> pd.DataFrame:
        """
        Compare performance across all kernels
        
        Returns:
            DataFrame with kernel comparison
        """
        comparison_data = []
        
        for kernel, results in self.results.items():
            row = {
                'Kernel': kernel,
                'Accuracy': results['metrics']['accuracy'],
                'Precision': results['metrics']['precision'],
                'Recall': results['metrics']['recall'],
                'F1-Score': results['metrics']['f1_score'],
                'AUC-ROC': results['metrics'].get('auc_roc', 0),
                'Training Time (s)': results['training_time'],
                'Best CV Score': results['best_cv_score']
            }
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data).sort_values('F1-Score', ascending=False)
    
    def plot_roc_curves(self, y_test: pd.Series) -> plt.Figure:
        """
        Plot ROC curves for all kernels
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (kernel, results) in enumerate(self.results.items()):
            y_pred_proba = results['probabilities']
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = results['metrics'].get('auc_roc', 0)
            
            ax.plot(fpr, tpr, color=colors[i % len(colors)], 
                   label=f'{kernel} (AUC = {auc:.3f})', linewidth=2)
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves - SVM Kernels Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_precision_recall_curves(self, y_test: pd.Series) -> plt.Figure:
        """
        Plot Precision-Recall curves for all kernels
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (kernel, results) in enumerate(self.results.items()):
            y_pred_proba = results['probabilities']
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            
            ax.plot(recall, precision, color=colors[i % len(colors)], 
                   label=f'{kernel}', linewidth=2)
        
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curves - SVM Kernels Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrices(self, y_test: pd.Series) -> plt.Figure:
        """
        Plot confusion matrices for all kernels
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        n_kernels = len(self.results)
        fig, axes = plt.subplots(1, n_kernels, figsize=(5 * n_kernels, 4))
        
        if n_kernels == 1:
            axes = [axes]
        
        for i, (kernel, results) in enumerate(self.results.items()):
            y_pred = results['predictions']
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'SVM ({kernel})')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        return fig
    
    def plot_hyperparameter_analysis(self, kernel: str = 'rbf') -> plt.Figure:
        """
        Plot hyperparameter analysis for a specific kernel
        
        Args:
            kernel: Kernel to analyze
        
        Returns:
            Matplotlib figure
        """
        if kernel not in self.results:
            raise ValueError(f"No results for kernel: {kernel}")
        
        # This would require storing grid search results
        # For now, create a placeholder plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, f'Hyperparameter analysis for {kernel} kernel\n(Implementation requires storing grid search results)', 
                ha='center', va='center', transform=ax.transAxes, fontsize=12)
        ax.set_title(f'Hyperparameter Analysis - SVM ({kernel})')
        
        return fig
    
    def get_best_model(self, metric: str = 'f1_score') -> Tuple[str, Any]:
        """
        Get the best performing model based on specified metric
        
        Args:
            metric: Metric to use for comparison
        
        Returns:
            Tuple of (best_kernel, best_model)
        """
        best_kernel = None
        best_score = -1
        
        for kernel, results in self.results.items():
            score = results['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_kernel = kernel
        
        return best_kernel, self.models[best_kernel]
    
    def plot_decision_boundary_2d(self, X: pd.DataFrame, y: pd.Series, 
                                 feature1: str, feature2: str,
                                 kernel: str = 'rbf', resolution: int = 100) -> plt.Figure:
        """
        Plot 2D decision boundary for two features
        
        Args:
            X: Feature matrix
            y: Target variable
            feature1: First feature name
            feature2: Second feature name
            kernel: Kernel to use
            resolution: Resolution of the mesh
        
        Returns:
            Matplotlib figure
        """
        if kernel not in self.models:
            raise ValueError(f"No model trained for kernel: {kernel}")
        
        # Select only the two features
        X_2d = X[[feature1, feature2]]
        X_2d_scaled = self.scaler.transform(X_2d)
        
        # Train model on 2D data
        model_2d = SVC(kernel=kernel, random_state=self.random_state)
        model_2d.fit(X_2d_scaled, y)
        
        # Create mesh
        x_min, x_max = X_2d_scaled[:, 0].min() - 1, X_2d_scaled[:, 0].max() + 1
        y_min, y_max = X_2d_scaled[:, 1].min() - 1, X_2d_scaled[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                            np.linspace(y_min, y_max, resolution))
        
        # Make predictions on mesh
        Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot decision boundary
        ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
        
        # Plot data points
        scatter = ax.scatter(X_2d_scaled[:, 0], X_2d_scaled[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
        
        ax.set_xlabel(feature1)
        ax.set_ylabel(feature2)
        ax.set_title(f'SVM Decision Boundary ({kernel} kernel)')
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax)
        
        plt.tight_layout()
        return fig
    
    def save_models(self, filepath_prefix: str = "models/svm") -> None:
        """
        Save trained models to files
        
        Args:
            filepath_prefix: Prefix for model file paths
        """
        for kernel, model in self.models.items():
            save_model(model, f"{filepath_prefix}_{kernel}.pkl")
        
        # Save scaler
        save_model(self.scaler, f"{filepath_prefix}_scaler.pkl")
        
        logger.info("SVM models saved successfully")
    
    def load_models(self, kernels: List[str], filepath_prefix: str = "models/svm") -> None:
        """
        Load trained models from files
        
        Args:
            kernels: List of kernels to load
            filepath_prefix: Prefix for model file paths
        """
        for kernel in kernels:
            try:
                self.models[kernel] = load_model(f"{filepath_prefix}_{kernel}.pkl")
                logger.info(f"SVM {kernel} model loaded")
            except FileNotFoundError:
                logger.warning(f"SVM {kernel} model file not found")
        
        try:
            self.scaler = load_model(f"{filepath_prefix}_scaler.pkl")
            logger.info("SVM scaler loaded")
        except FileNotFoundError:
            logger.warning("SVM scaler file not found")
    
    def predict(self, X: pd.DataFrame, kernel: str = 'rbf') -> np.ndarray:
        """
        Make predictions using specified kernel model
        
        Args:
            X: Feature matrix
            kernel: Kernel to use for prediction
        
        Returns:
            Predictions array
        """
        if kernel not in self.models:
            raise ValueError(f"No model trained for kernel: {kernel}")
        
        X_scaled = self.scaler.transform(X)
        return self.models[kernel].predict(X_scaled)
    
    def predict_proba(self, X: pd.DataFrame, kernel: str = 'rbf') -> np.ndarray:
        """
        Make probability predictions using specified kernel model
        
        Args:
            X: Feature matrix
            kernel: Kernel to use for prediction
        
        Returns:
            Probability predictions array
        """
        if kernel not in self.models:
            raise ValueError(f"No model trained for kernel: {kernel}")
        
        X_scaled = self.scaler.transform(X)
        return self.models[kernel].predict_proba(X)
    
    def get_support_vectors_info(self, kernel: str = 'rbf') -> Dict[str, Any]:
        """
        Get information about support vectors
        
        Args:
            kernel: Kernel to analyze
        
        Returns:
            Dictionary with support vector information
        """
        if kernel not in self.models:
            raise ValueError(f"No model trained for kernel: {kernel}")
        
        model = self.models[kernel]
        
        return {
            'n_support_vectors': model.n_support_,
            'support_vectors': model.support_vectors_,
            'support_vector_indices': model.support_,
            'dual_coef': model.dual_coef_,
            'intercept': model.intercept_
        }
