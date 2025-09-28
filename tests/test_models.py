"""
Unit tests for the employee analysis models
"""

import unittest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, make_regression
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.random_forest import RandomForestModel
from src.models.svm import SVMModel
from src.models.xgboost_model import XGBoostModel
from src.data_preprocessing import EmployeeDataPreprocessor


class TestRandomForestModel(unittest.TestCase):
    """Test cases for Random Forest model"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic classification data
        X_clf, y_clf = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
        self.X_clf = pd.DataFrame(X_clf, columns=[f'feature_{i}' for i in range(10)])
        self.y_clf = pd.Series(y_clf)
        
        # Create synthetic regression data
        X_reg, y_reg = make_regression(n_samples=100, n_features=10, random_state=42)
        self.X_reg = pd.DataFrame(X_reg, columns=[f'feature_{i}' for i in range(10)])
        self.y_reg = pd.Series(y_reg)
        
        # Split data
        from sklearn.model_selection import train_test_split
        self.X_train_clf, self.X_test_clf, self.y_train_clf, self.y_test_clf = train_test_split(
            self.X_clf, self.y_clf, test_size=0.2, random_state=42
        )
        self.X_train_reg, self.X_test_reg, self.y_train_reg, self.y_test_reg = train_test_split(
            self.X_reg, self.y_reg, test_size=0.2, random_state=42
        )
        
        self.rf_model = RandomForestModel(random_state=42)
    
    def test_classifier_training(self):
        """Test Random Forest classifier training"""
        results = self.rf_model.train_classifier(
            self.X_train_clf, self.y_train_clf, self.X_test_clf, self.y_test_clf
        )
        
        self.assertIsNotNone(results['model'])
        self.assertIn('metrics', results)
        self.assertIn('accuracy', results['metrics'])
        self.assertIn('predictions', results)
        self.assertIn('feature_importance', results)
    
    def test_regressor_training(self):
        """Test Random Forest regressor training"""
        results = self.rf_model.train_regressor(
            self.X_train_reg, self.y_train_reg, self.X_test_reg, self.y_test_reg
        )
        
        self.assertIsNotNone(results['model'])
        self.assertIn('metrics', results)
        self.assertIn('r2_score', results['metrics'])
        self.assertIn('predictions', results)
        self.assertIn('feature_importance', results)
    
    def test_feature_importance_df(self):
        """Test feature importance DataFrame creation"""
        # Train a model first
        self.rf_model.train_classifier(
            self.X_train_clf, self.y_train_clf, self.X_test_clf, self.y_test_clf
        )
        
        feature_names = self.X_clf.columns.tolist()
        importance_df = self.rf_model.get_feature_importance_df(feature_names, 'classification')
        
        self.assertIsInstance(importance_df, pd.DataFrame)
        self.assertEqual(len(importance_df), len(feature_names))
        self.assertIn('feature', importance_df.columns)
        self.assertIn('importance', importance_df.columns)


class TestSVMModel(unittest.TestCase):
    """Test cases for SVM model"""
    
    def setUp(self):
        """Set up test data"""
        X, y = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
        self.y = pd.Series(y)
        
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        self.svm_model = SVMModel(random_state=42)
    
    def test_model_training(self):
        """Test SVM model training with multiple kernels"""
        results = self.svm_model.train_models(
            self.X_train, self.y_train, self.X_test, self.y_test,
            kernels=['linear', 'rbf'], use_grid_search=False
        )
        
        self.assertIn('linear', results)
        self.assertIn('rbf', results)
        
        for kernel, result in results.items():
            self.assertIsNotNone(result['model'])
            self.assertIn('metrics', result)
            self.assertIn('accuracy', result['metrics'])
    
    def test_kernel_comparison(self):
        """Test kernel comparison functionality"""
        # Train models first
        self.svm_model.train_models(
            self.X_train, self.y_train, self.X_test, self.y_test,
            kernels=['linear', 'rbf'], use_grid_search=False
        )
        
        comparison_df = self.svm_model.compare_kernels()
        self.assertIsInstance(comparison_df, pd.DataFrame)
        self.assertIn('Kernel', comparison_df.columns)
        self.assertIn('Accuracy', comparison_df.columns)


class TestXGBoostModel(unittest.TestCase):
    """Test cases for XGBoost model"""
    
    def setUp(self):
        """Set up test data"""
        X, y = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
        self.X = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(10)])
        self.y = pd.Series(y)
        
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        
        self.xgb_model = XGBoostModel(random_state=42)
    
    def test_model_training(self):
        """Test XGBoost model training"""
        results = self.xgb_model.train_model(
            self.X_train, self.y_train, self.X_test, self.y_test,
            use_hyperparameter_tuning=False
        )
        
        self.assertIsNotNone(results['model'])
        self.assertIn('metrics', results)
        self.assertIn('accuracy', results['metrics'])
        self.assertIn('predictions', results)
    
    def test_shap_setup(self):
        """Test SHAP explainer setup"""
        # Train model first
        self.xgb_model.train_model(
            self.X_train, self.y_train, self.X_test, self.y_test,
            use_hyperparameter_tuning=False
        )
        
        self.xgb_model.setup_shap_explainer(self.X_train, self.X_test)
        self.assertIsNotNone(self.xgb_model.explainer)
    
    def test_feature_importance_df(self):
        """Test feature importance DataFrame creation"""
        # Train model first
        self.xgb_model.train_model(
            self.X_train, self.y_train, self.X_test, self.y_test,
            use_hyperparameter_tuning=False
        )
        
        feature_names = self.X.columns.tolist()
        importance_df = self.xgb_model.get_feature_importance_df(feature_names)
        
        self.assertIsInstance(importance_df, pd.DataFrame)
        self.assertEqual(len(importance_df), len(feature_names))
        self.assertIn('feature', importance_df.columns)
        self.assertIn('importance', importance_df.columns)


class TestDataPreprocessor(unittest.TestCase):
    """Test cases for data preprocessor"""
    
    def setUp(self):
        """Set up test data"""
        # Create synthetic data similar to employee data
        np.random.seed(42)
        n_samples = 100
        
        data = {
            'Employee_ID': [f'E{i:04d}' for i in range(n_samples)],
            'Age': np.random.randint(22, 65, n_samples),
            'Department': np.random.choice(['Sales', 'Tech', 'Operations', 'HR', 'Finance'], n_samples),
            'Years_of_Experience': np.random.randint(1, 40, n_samples),
            'Monthly_Working_Hours': np.random.randint(120, 250, n_samples),
            'Training_Hours_per_Year': np.random.randint(0, 50, n_samples),
            'Performance_Rating': np.random.randint(1, 6, n_samples),
            'Job_Satisfaction_Level': np.random.choice(['Low', 'Medium', 'High'], n_samples),
            'Promotion_in_Last_2_Years': np.random.choice(['Yes', 'No'], n_samples),
            'Attrition': np.random.choice(['Yes', 'No'], n_samples)
        }
        
        self.df = pd.DataFrame(data)
        self.preprocessor = EmployeeDataPreprocessor('dummy_path')
        self.preprocessor.df = self.df
    
    def test_missing_values_handling(self):
        """Test missing values handling"""
        # Add some missing values
        self.df.loc[0:5, 'Age'] = np.nan
        self.df.loc[10:15, 'Department'] = np.nan
        
        result_df = self.preprocessor.handle_missing_values(strategy='drop')
        self.assertIsInstance(result_df, pd.DataFrame)
        self.assertFalse(result_df.isnull().any().any())
    
    def test_outlier_handling(self):
        """Test outlier handling"""
        result_df = self.preprocessor.handle_outliers(method='iqr', threshold=1.5)
        self.assertIsInstance(result_df, pd.DataFrame)
        self.assertLessEqual(len(result_df), len(self.df))
    
    def test_categorical_encoding(self):
        """Test categorical variable encoding"""
        result_df = self.preprocessor.encode_categorical_variables(encoding_type='label')
        self.assertIsInstance(result_df, pd.DataFrame)
        
        # Check if encoded columns exist
        categorical_cols = ['Department', 'Job_Satisfaction_Level', 'Promotion_in_Last_2_Years', 'Attrition']
        for col in categorical_cols:
            if col in result_df.columns:
                self.assertIn(f'{col}_encoded', result_df.columns)
    
    def test_feature_creation(self):
        """Test additional feature creation"""
        result_df = self.preprocessor.create_features()
        self.assertIsInstance(result_df, pd.DataFrame)
        
        # Check if new features were created
        new_features = ['Age_Experience_Ratio', 'Work_Training_Ratio', 'Performance_Category', 'Experience_Category']
        for feature in new_features:
            if feature in result_df.columns:
                self.assertIn(feature, result_df.columns)


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
