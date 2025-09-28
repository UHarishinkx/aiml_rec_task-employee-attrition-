"""
Comprehensive visualization functions for employee analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class EmployeeVisualizer:
    """
    Comprehensive visualization class for employee analysis
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def plot_data_distribution(self, df: pd.DataFrame, 
                              numerical_cols: List[str] = None,
                              categorical_cols: List[str] = None) -> plt.Figure:
        """
        Plot distribution of all features
        
        Args:
            df: DataFrame to visualize
            numerical_cols: List of numerical columns
            categorical_cols: List of categorical columns
        
        Returns:
            Matplotlib figure
        """
        if numerical_cols is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if categorical_cols is None:
            categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        n_numerical = len(numerical_cols)
        n_categorical = len(categorical_cols)
        
        fig, axes = plt.subplots(
            (n_numerical + n_categorical + 1) // 2, 2, 
            figsize=(self.figsize[0], self.figsize[1] * ((n_numerical + n_categorical + 1) // 2))
        )
        axes = axes.flatten()
        
        # Plot numerical distributions
        for i, col in enumerate(numerical_cols):
            if i < len(axes):
                axes[i].hist(df[col].dropna(), bins=30, alpha=0.7, color=self.colors[i % len(self.colors)])
                axes[i].set_title(f'Distribution of {col}')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')
        
        # Plot categorical distributions
        for i, col in enumerate(categorical_cols):
            idx = i + n_numerical
            if idx < len(axes):
                value_counts = df[col].value_counts()
                axes[idx].bar(range(len(value_counts)), value_counts.values, 
                             color=self.colors[idx % len(self.colors)])
                axes[idx].set_title(f'Distribution of {col}')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Count')
                axes[idx].set_xticks(range(len(value_counts)))
                axes[idx].set_xticklabels(value_counts.index, rotation=45)
        
        # Hide unused subplots
        for i in range(n_numerical + n_categorical, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def plot_correlation_matrix(self, df: pd.DataFrame, 
                               numerical_cols: List[str] = None) -> plt.Figure:
        """
        Plot correlation matrix heatmap
        
        Args:
            df: DataFrame to analyze
            numerical_cols: List of numerical columns
        
        Returns:
            Matplotlib figure
        """
        if numerical_cols is None:
            numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = df[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=self.figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
        
        ax.set_title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        return fig
    
    def plot_attrition_analysis(self, df: pd.DataFrame) -> plt.Figure:
        """
        Plot comprehensive attrition analysis
        
        Args:
            df: DataFrame with attrition data
        
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Attrition distribution
        attrition_counts = df['Attrition'].value_counts()
        axes[0, 0].pie(attrition_counts.values, labels=attrition_counts.index, 
                      autopct='%1.1f%%', colors=self.colors[:2])
        axes[0, 0].set_title('Attrition Distribution')
        
        # 2. Attrition by Department
        dept_attrition = pd.crosstab(df['Department'], df['Attrition'])
        dept_attrition.plot(kind='bar', ax=axes[0, 1], color=self.colors[:2])
        axes[0, 1].set_title('Attrition by Department')
        axes[0, 1].set_xlabel('Department')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Attrition by Job Satisfaction
        satisfaction_attrition = pd.crosstab(df['Job_Satisfaction_Level'], df['Attrition'])
        satisfaction_attrition.plot(kind='bar', ax=axes[0, 2], color=self.colors[:2])
        axes[0, 2].set_title('Attrition by Job Satisfaction')
        axes[0, 2].set_xlabel('Job Satisfaction Level')
        axes[0, 2].set_ylabel('Count')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Age distribution by Attrition
        df.boxplot(column='Age', by='Attrition', ax=axes[1, 0])
        axes[1, 0].set_title('Age Distribution by Attrition')
        axes[1, 0].set_xlabel('Attrition')
        axes[1, 0].set_ylabel('Age')
        
        # 5. Years of Experience by Attrition
        df.boxplot(column='Years_of_Experience', by='Attrition', ax=axes[1, 1])
        axes[1, 1].set_title('Years of Experience by Attrition')
        axes[1, 1].set_xlabel('Attrition')
        axes[1, 1].set_ylabel('Years of Experience')
        
        # 6. Monthly Working Hours by Attrition
        df.boxplot(column='Monthly_Working_Hours', by='Attrition', ax=axes[1, 2])
        axes[1, 2].set_title('Monthly Working Hours by Attrition')
        axes[1, 2].set_xlabel('Attrition')
        axes[1, 2].set_ylabel('Monthly Working Hours')
        
        plt.suptitle('Comprehensive Attrition Analysis', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_performance_analysis(self, df: pd.DataFrame) -> plt.Figure:
        """
        Plot comprehensive performance analysis
        
        Args:
            df: DataFrame with performance data
        
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Performance Rating distribution
        performance_counts = df['Performance_Rating'].value_counts().sort_index()
        axes[0, 0].bar(performance_counts.index, performance_counts.values, 
                      color=self.colors[:len(performance_counts)])
        axes[0, 0].set_title('Performance Rating Distribution')
        axes[0, 0].set_xlabel('Performance Rating')
        axes[0, 0].set_ylabel('Count')
        
        # 2. Performance by Department
        dept_performance = df.groupby('Department')['Performance_Rating'].mean()
        dept_performance.plot(kind='bar', ax=axes[0, 1], color=self.colors[:len(dept_performance)])
        axes[0, 1].set_title('Average Performance by Department')
        axes[0, 1].set_xlabel('Department')
        axes[0, 1].set_ylabel('Average Performance Rating')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Performance by Job Satisfaction
        satisfaction_performance = df.groupby('Job_Satisfaction_Level')['Performance_Rating'].mean()
        satisfaction_performance.plot(kind='bar', ax=axes[0, 2], color=self.colors[:len(satisfaction_performance)])
        axes[0, 2].set_title('Average Performance by Job Satisfaction')
        axes[0, 2].set_xlabel('Job Satisfaction Level')
        axes[0, 2].set_ylabel('Average Performance Rating')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. Performance vs Age
        df.plot.scatter(x='Age', y='Performance_Rating', ax=axes[1, 0], alpha=0.6)
        axes[1, 0].set_title('Performance Rating vs Age')
        axes[1, 0].set_xlabel('Age')
        axes[1, 0].set_ylabel('Performance Rating')
        
        # 5. Performance vs Years of Experience
        df.plot.scatter(x='Years_of_Experience', y='Performance_Rating', ax=axes[1, 1], alpha=0.6)
        axes[1, 1].set_title('Performance Rating vs Years of Experience')
        axes[1, 1].set_xlabel('Years of Experience')
        axes[1, 1].set_ylabel('Performance Rating')
        
        # 6. Performance vs Training Hours
        df.plot.scatter(x='Training_Hours_per_Year', y='Performance_Rating', ax=axes[1, 2], alpha=0.6)
        axes[1, 2].set_title('Performance Rating vs Training Hours per Year')
        axes[1, 2].set_xlabel('Training Hours per Year')
        axes[1, 2].set_ylabel('Performance Rating')
        
        plt.suptitle('Comprehensive Performance Analysis', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_model_comparison(self, model_results: Dict[str, Dict[str, float]]) -> plt.Figure:
        """
        Plot model performance comparison
        
        Args:
            model_results: Dictionary with model results
        
        Returns:
            Matplotlib figure
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        models = list(model_results.keys())
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Plot each metric
        for i, metric in enumerate(metrics):
            if i < len(axes):
                values = [model_results[model].get(metric, 0) for model in models]
                bars = axes[i].bar(models, values, color=self.colors[:len(models)])
                axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
                axes[i].set_ylabel(metric.replace("_", " ").title())
                axes[i].tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                               f'{value:.3f}', ha='center', va='bottom')
        
        # Hide unused subplots
        for i in range(len(metrics), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle('Model Performance Comparison', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_feature_importance_comparison(self, importance_data: Dict[str, np.ndarray], 
                                         feature_names: List[str], 
                                         top_n: int = 10) -> plt.Figure:
        """
        Plot feature importance comparison across models
        
        Args:
            importance_data: Dictionary with model names and importance arrays
            feature_names: List of feature names
            top_n: Number of top features to display
        
        Returns:
            Matplotlib figure
        """
        n_models = len(importance_data)
        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 8))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, importance) in enumerate(importance_data.items()):
            # Get top N features
            indices = np.argsort(importance)[::-1][:top_n]
            top_features = [feature_names[j] for j in indices]
            top_importance = importance[indices]
            
            bars = axes[i].barh(range(len(top_features)), top_importance, 
                               color=self.colors[i % len(self.colors)])
            axes[i].set_yticks(range(len(top_features)))
            axes[i].set_yticklabels(top_features)
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'{model_name} - Top {top_n} Features')
            axes[i].invert_yaxis()
            
            # Add value labels
            for j, bar in enumerate(bars):
                width = bar.get_width()
                axes[i].text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                           f'{width:.3f}', ha='left', va='center')
        
        plt.suptitle('Feature Importance Comparison Across Models', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_roc_curves_comparison(self, roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]]) -> plt.Figure:
        """
        Plot ROC curves comparison
        
        Args:
            roc_data: Dictionary with model names and (fpr, tpr, auc) tuples
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for i, (model_name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
            ax.plot(fpr, tpr, color=self.colors[i % len(self.colors)], 
                   linewidth=2, label=f'{model_name} (AUC = {auc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrices_comparison(self, cm_data: Dict[str, np.ndarray]) -> plt.Figure:
        """
        Plot confusion matrices comparison
        
        Args:
            cm_data: Dictionary with model names and confusion matrices
        
        Returns:
            Matplotlib figure
        """
        n_models = len(cm_data)
        fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, cm) in enumerate(cm_data.items()):
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{model_name} - Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.suptitle('Confusion Matrices Comparison', fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_learning_curves_comparison(self, learning_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> plt.Figure:
        """
        Plot learning curves comparison
        
        Args:
            learning_data: Dictionary with model names and (train_sizes, train_scores, val_scores) tuples
        
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for i, (model_name, (train_sizes, train_scores, val_scores)) in enumerate(learning_data.items()):
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            ax.plot(train_sizes, train_mean, 'o-', color=self.colors[i % len(self.colors)], 
                   label=f'{model_name} - Training')
            ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                           alpha=0.1, color=self.colors[i % len(self.colors)])
            
            ax.plot(train_sizes, val_mean, 'o-', color=self.colors[i % len(self.colors)], 
                   linestyle='--', label=f'{model_name} - Validation')
            ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                           alpha=0.1, color=self.colors[i % len(self.colors)])
        
        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('Score')
        ax.set_title('Learning Curves Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_training_time_comparison(self, training_times: Dict[str, float]) -> plt.Figure:
        """
        Plot training time comparison
        
        Args:
            training_times: Dictionary with model names and training times
        
        Returns:
            Matplotlib figure
        """
        models = list(training_times.keys())
        times = list(training_times.values())
        
        fig, ax = plt.subplots(figsize=self.figsize)
        bars = ax.bar(models, times, color=self.colors[:len(models)])
        ax.set_title('Training Time Comparison')
        ax.set_ylabel('Training Time (seconds)')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, time in zip(bars, times):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{time:.2f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        return fig
    
    def save_plot(self, fig: plt.Figure, filepath: str, dpi: int = 300) -> None:
        """
        Save plot to file
        
        Args:
            fig: Matplotlib figure
            filepath: Path to save the plot
            dpi: Resolution for saving
        """
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        logger.info(f"Plot saved to {filepath}")
    
    def create_summary_dashboard(self, df: pd.DataFrame) -> plt.Figure:
        """
        Create a comprehensive summary dashboard
        
        Args:
            df: DataFrame to analyze
        
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=(20, 16))
        
        # Create grid layout
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # 1. Attrition distribution (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        attrition_counts = df['Attrition'].value_counts()
        ax1.pie(attrition_counts.values, labels=attrition_counts.index, autopct='%1.1f%%')
        ax1.set_title('Attrition Distribution')
        
        # 2. Performance distribution (top right)
        ax2 = fig.add_subplot(gs[0, 1])
        performance_counts = df['Performance_Rating'].value_counts().sort_index()
        ax2.bar(performance_counts.index, performance_counts.values)
        ax2.set_title('Performance Rating Distribution')
        ax2.set_xlabel('Performance Rating')
        ax2.set_ylabel('Count')
        
        # 3. Department distribution (top middle left)
        ax3 = fig.add_subplot(gs[0, 2])
        dept_counts = df['Department'].value_counts()
        ax3.bar(range(len(dept_counts)), dept_counts.values)
        ax3.set_title('Department Distribution')
        ax3.set_xticks(range(len(dept_counts)))
        ax3.set_xticklabels(dept_counts.index, rotation=45)
        
        # 4. Job satisfaction distribution (top middle right)
        ax4 = fig.add_subplot(gs[0, 3])
        satisfaction_counts = df['Job_Satisfaction_Level'].value_counts()
        ax4.bar(range(len(satisfaction_counts)), satisfaction_counts.values)
        ax4.set_title('Job Satisfaction Distribution')
        ax4.set_xticks(range(len(satisfaction_counts)))
        ax4.set_xticklabels(satisfaction_counts.index, rotation=45)
        
        # 5. Age distribution (middle left)
        ax5 = fig.add_subplot(gs[1, 0])
        ax5.hist(df['Age'], bins=30, alpha=0.7)
        ax5.set_title('Age Distribution')
        ax5.set_xlabel('Age')
        ax5.set_ylabel('Frequency')
        
        # 6. Years of experience distribution (middle right)
        ax6 = fig.add_subplot(gs[1, 1])
        ax6.hist(df['Years_of_Experience'], bins=30, alpha=0.7)
        ax6.set_title('Years of Experience Distribution')
        ax6.set_xlabel('Years of Experience')
        ax6.set_ylabel('Frequency')
        
        # 7. Monthly working hours distribution (middle middle left)
        ax7 = fig.add_subplot(gs[1, 2])
        ax7.hist(df['Monthly_Working_Hours'], bins=30, alpha=0.7)
        ax7.set_title('Monthly Working Hours Distribution')
        ax7.set_xlabel('Monthly Working Hours')
        ax7.set_ylabel('Frequency')
        
        # 8. Training hours distribution (middle middle right)
        ax8 = fig.add_subplot(gs[1, 3])
        ax8.hist(df['Training_Hours_per_Year'], bins=30, alpha=0.7)
        ax8.set_title('Training Hours per Year Distribution')
        ax8.set_xlabel('Training Hours per Year')
        ax8.set_ylabel('Frequency')
        
        # 9. Attrition by Department (bottom left)
        ax9 = fig.add_subplot(gs[2, :2])
        dept_attrition = pd.crosstab(df['Department'], df['Attrition'])
        dept_attrition.plot(kind='bar', ax=ax9)
        ax9.set_title('Attrition by Department')
        ax9.set_xlabel('Department')
        ax9.set_ylabel('Count')
        ax9.tick_params(axis='x', rotation=45)
        
        # 10. Performance by Department (bottom right)
        ax10 = fig.add_subplot(gs[2, 2:])
        dept_performance = df.groupby('Department')['Performance_Rating'].mean()
        dept_performance.plot(kind='bar', ax=ax10)
        ax10.set_title('Average Performance by Department')
        ax10.set_xlabel('Department')
        ax10.set_ylabel('Average Performance Rating')
        ax10.tick_params(axis='x', rotation=45)
        
        # 11. Correlation heatmap (bottom)
        ax11 = fig.add_subplot(gs[3, :])
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numerical_cols].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax11)
        ax11.set_title('Correlation Matrix of Numerical Features')
        
        plt.suptitle('Employee Analysis - Comprehensive Dashboard', fontsize=20, y=0.98)
        return fig
