"""
Comprehensive model comparison and evaluation module
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple
import logging
from sklearn.metrics import roc_curve, auc, confusion_matrix
from src.utils.metrics import calculate_statistical_significance, calculate_model_comparison_metrics
from src.visualization.plots import EmployeeVisualizer

logger = logging.getLogger(__name__)


class ModelComparator:
    """
    Comprehensive model comparison and evaluation class
    """
    
    def __init__(self):
        """
        Initialize model comparator
        """
        self.results = {}
        self.comparison_df = None
        self.visualizer = EmployeeVisualizer()
        
    def add_model_results(self, model_name: str, results: Dict[str, Any]) -> None:
        """
        Add model results for comparison
        
        Args:
            model_name: Name of the model
            results: Dictionary containing model results
        """
        self.results[model_name] = results
        logger.info(f"Added results for {model_name}")
    
    def create_comparison_dataframe(self) -> pd.DataFrame:
        """
        Create comprehensive comparison DataFrame
        
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, results in self.results.items():
            metrics = results.get('metrics', {})
            training_time = results.get('training_time', 0)
            cv_mean = results.get('cv_mean', 0)
            cv_std = results.get('cv_std', 0)
            
            row = {
                'Model': model_name,
                'Accuracy': metrics.get('accuracy', 0),
                'Precision': metrics.get('precision', 0),
                'Recall': metrics.get('recall', 0),
                'F1-Score': metrics.get('f1_score', 0),
                'AUC-ROC': metrics.get('auc_roc', 0),
                'Training Time (s)': training_time,
                'CV Mean': cv_mean,
                'CV Std': cv_std
            }
            comparison_data.append(row)
        
        self.comparison_df = pd.DataFrame(comparison_data)
        return self.comparison_df
    
    def get_best_model(self, metric: str = 'f1_score') -> Tuple[str, Dict[str, Any]]:
        """
        Get the best performing model based on specified metric
        
        Args:
            metric: Metric to use for comparison
        
        Returns:
            Tuple of (best_model_name, best_model_results)
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        best_model = None
        best_score = -1
        
        for model_name, results in self.results.items():
            score = results.get('metrics', {}).get(metric, 0)
            if score > best_score:
                best_score = score
                best_model = model_name
        
        return best_model, self.results[best_model]
    
    def plot_performance_comparison(self) -> plt.Figure:
        """
        Plot comprehensive performance comparison
        
        Returns:
            Matplotlib figure
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        # Create comparison DataFrame
        comparison_df = self.create_comparison_dataframe()
        
        # Plot performance metrics
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        models = comparison_df['Model'].tolist()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i < len(axes):
                values = comparison_df[metric].tolist()
                bars = axes[i].bar(models, values, color=plt.cm.Set3(np.linspace(0, 1, len(models))))
                axes[i].set_title(f'{metric} Comparison')
                axes[i].set_ylabel(metric)
                axes[i].tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                               f'{value:.3f}', ha='center', va='bottom')
        
        # Training time comparison
        if len(axes) > len(metrics):
            times = comparison_df['Training Time (s)'].tolist()
            bars = axes[len(metrics)].bar(models, times, color=plt.cm.Set3(np.linspace(0, 1, len(models))))
            axes[len(metrics)].set_title('Training Time Comparison')
            axes[len(metrics)].set_ylabel('Training Time (seconds)')
            axes[len(metrics)].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, time in zip(bars, times):
                height = bar.get_height()
                axes[len(metrics)].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                                       f'{time:.2f}s', ha='center', va='bottom')
        
        # Hide unused subplots
        for i in range(len(metrics) + 1, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Comprehensive Model Performance Comparison', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_roc_curves_comparison(self, y_test: np.ndarray) -> plt.Figure:
        """
        Plot ROC curves comparison
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.results)))
        
        for i, (model_name, results) in enumerate(self.results.items()):
            y_pred_proba = results.get('probabilities')
            if y_pred_proba is not None:
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                auc_score = auc(fpr, tpr)
                ax.plot(fpr, tpr, color=colors[i], linewidth=2, 
                       label=f'{model_name} (AUC = {auc_score:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrices_comparison(self, y_test: np.ndarray) -> plt.Figure:
        """
        Plot confusion matrices comparison
        
        Args:
            y_test: True test labels
        
        Returns:
            Matplotlib figure
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        n_models = len(self.results)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, results) in enumerate(self.results.items()):
            y_pred = results.get('predictions')
            if y_pred is not None:
                cm = confusion_matrix(y_test, y_pred)
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
                axes[i].set_title(f'{model_name} - Confusion Matrix')
                axes[i].set_xlabel('Predicted')
                axes[i].set_ylabel('Actual')
        
        plt.suptitle('Confusion Matrices Comparison', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_feature_importance_comparison(self, feature_names: List[str], 
                                         top_n: int = 10) -> plt.Figure:
        """
        Plot feature importance comparison
        
        Args:
            feature_names: List of feature names
            top_n: Number of top features to display
        
        Returns:
            Matplotlib figure
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        # Collect feature importance data
        importance_data = {}
        for model_name, results in self.results.items():
            feature_importance = results.get('feature_importance')
            if feature_importance is not None:
                importance_data[model_name] = feature_importance
        
        if not importance_data:
            raise ValueError("No feature importance data available")
        
        return self.visualizer.plot_feature_importance_comparison(
            importance_data, feature_names, top_n
        )
    
    def perform_statistical_tests(self, y_test: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """
        Perform statistical significance tests between models
        
        Args:
            y_test: True test labels
        
        Returns:
            Dictionary with statistical test results
        """
        if len(self.results) < 2:
            logger.warning("Need at least 2 models for statistical comparison")
            return {}
        
        model_names = list(self.results.keys())
        statistical_results = {}
        
        # Compare each pair of models
        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                model1_name = model_names[i]
                model2_name = model_names[j]
                
                model1_pred = self.results[model1_name].get('predictions')
                model2_pred = self.results[model2_name].get('predictions')
                
                if model1_pred is not None and model2_pred is not None:
                    test_results = calculate_statistical_significance(
                        y_test, model1_pred, model2_pred
                    )
                    
                    comparison_key = f"{model1_name}_vs_{model2_name}"
                    statistical_results[comparison_key] = test_results
                    
                    logger.info(f"Statistical test between {model1_name} and {model2_name}: "
                              f"p-value = {test_results.get('mcnemar_pvalue', 'N/A')}")
        
        return statistical_results
    
    def generate_comprehensive_report(self, y_test: np.ndarray, 
                                    feature_names: List[str]) -> Dict[str, Any]:
        """
        Generate comprehensive model comparison report
        
        Args:
            y_test: True test labels
            feature_names: List of feature names
        
        Returns:
            Dictionary with comprehensive report
        """
        if not self.results:
            raise ValueError("No model results available for comparison")
        
        # Create comparison DataFrame
        comparison_df = self.create_comparison_dataframe()
        
        # Get best model
        best_model_name, best_model_results = self.get_best_model('f1_score')
        
        # Perform statistical tests
        statistical_results = self.perform_statistical_tests(y_test)
        
        # Calculate additional metrics
        report = {
            'comparison_dataframe': comparison_df,
            'best_model': {
                'name': best_model_name,
                'results': best_model_results
            },
            'statistical_tests': statistical_results,
            'summary_statistics': {
                'total_models': len(self.results),
                'best_accuracy': comparison_df['Accuracy'].max(),
                'best_f1_score': comparison_df['F1-Score'].max(),
                'best_auc_roc': comparison_df['AUC-ROC'].max(),
                'fastest_training': comparison_df['Training Time (s)'].min(),
                'most_stable': comparison_df['CV Std'].min()
            }
        }
        
        return report
    
    def print_comparison_summary(self) -> None:
        """
        Print formatted comparison summary
        """
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        
        # Display comparison table
        print("\nPerformance Metrics:")
        print("-" * 50)
        display_df = self.comparison_df.copy()
        for col in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            display_df[col] = display_df[col].apply(lambda x: f"{x:.4f}")
        print(display_df.to_string(index=False))
        
        # Best model for each metric
        print("\nBest Models by Metric:")
        print("-" * 30)
        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            best_idx = self.comparison_df[metric].idxmax()
            best_model = self.comparison_df.loc[best_idx, 'Model']
            best_score = self.comparison_df.loc[best_idx, metric]
            print(f"{metric}: {best_model} ({best_score:.4f})")
        
        # Training time analysis
        print("\nTraining Time Analysis:")
        print("-" * 25)
        fastest_idx = self.comparison_df['Training Time (s)'].idxmin()
        fastest_model = self.comparison_df.loc[fastest_idx, 'Model']
        fastest_time = self.comparison_df.loc[fastest_idx, 'Training Time (s)']
        print(f"Fastest Training: {fastest_model} ({fastest_time:.2f}s)")
        
        slowest_idx = self.comparison_df['Training Time (s)'].idxmax()
        slowest_model = self.comparison_df.loc[slowest_idx, 'Model']
        slowest_time = self.comparison_df.loc[slowest_idx, 'Training Time (s)']
        print(f"Slowest Training: {slowest_model} ({slowest_time:.2f}s)")
        
        print("="*80)
    
    def save_comparison_results(self, filepath: str) -> None:
        """
        Save comparison results to CSV
        
        Args:
            filepath: Path to save the results
        """
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        self.comparison_df.to_csv(filepath, index=False)
        logger.info(f"Comparison results saved to {filepath}")
    
    def create_model_ranking(self, weights: Dict[str, float] = None) -> pd.DataFrame:
        """
        Create model ranking based on weighted metrics
        
        Args:
            weights: Dictionary with metric weights (default: equal weights)
        
        Returns:
            DataFrame with model rankings
        """
        if self.comparison_df is None:
            self.create_comparison_dataframe()
        
        if weights is None:
            weights = {
                'Accuracy': 0.2,
                'Precision': 0.2,
                'Recall': 0.2,
                'F1-Score': 0.2,
                'AUC-ROC': 0.2
            }
        
        # Normalize metrics to 0-1 scale
        normalized_df = self.comparison_df.copy()
        for metric in weights.keys():
            if metric in normalized_df.columns:
                min_val = normalized_df[metric].min()
                max_val = normalized_df[metric].max()
                if max_val > min_val:
                    normalized_df[f'{metric}_normalized'] = (normalized_df[metric] - min_val) / (max_val - min_val)
                else:
                    normalized_df[f'{metric}_normalized'] = 1.0
        
        # Calculate weighted score
        normalized_df['Weighted_Score'] = 0
        for metric, weight in weights.items():
            if f'{metric}_normalized' in normalized_df.columns:
                normalized_df['Weighted_Score'] += weight * normalized_df[f'{metric}_normalized']
        
        # Sort by weighted score
        ranking_df = normalized_df.sort_values('Weighted_Score', ascending=False).reset_index(drop=True)
        ranking_df['Rank'] = range(1, len(ranking_df) + 1)
        
        return ranking_df[['Rank', 'Model', 'Weighted_Score'] + list(weights.keys())]
