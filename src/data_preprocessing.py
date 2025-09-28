"""
Comprehensive data preprocessing module for employee analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Any, List
import logging
from src.utils.helpers import get_data_summary, print_data_summary, validate_dataframe

logger = logging.getLogger(__name__)


class EmployeeDataPreprocessor:
    """
    Comprehensive data preprocessing class for employee analysis
    """
    
    def __init__(self, data_path: str):
        """
        Initialize preprocessor with data path
        
        Args:
            data_path: Path to the CSV file
        """
        self.data_path = data_path
        self.df = None
        self.processed_df = None
        self.encoders = {}
        self.scalers = {}
        self.feature_columns = []
        self.target_columns = []
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Returns:
            Loaded DataFrame
        """
        try:
            self.df = pd.read_csv(self.data_path)
            logger.info(f"Data loaded successfully. Shape: {self.df.shape}")
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def explore_data(self) -> Dict[str, Any]:
        """
        Perform comprehensive exploratory data analysis
        
        Returns:
            Dictionary with data summary
        """
        if self.df is None:
            self.load_data()
        
        # Basic info
        summary = get_data_summary(self.df)
        print_data_summary(summary)
        
        # Display first few rows
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        # Display data types and info
        print("\nData Info:")
        print(self.df.info())
        
        # Display statistical summary
        print("\nStatistical Summary:")
        print(self.df.describe())
        
        # Check for missing values
        missing_data = self.df.isnull().sum()
        if missing_data.sum() > 0:
            print("\nMissing Values:")
            print(missing_data[missing_data > 0])
        else:
            print("\nNo missing values found!")
        
        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        print(f"\nDuplicate rows: {duplicates}")
        
        return summary
    
    def handle_missing_values(self, strategy: str = 'drop') -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            strategy: Strategy to handle missing values ('drop', 'mean', 'median', 'mode')
        
        Returns:
            DataFrame with missing values handled
        """
        if self.df is None:
            self.load_data()
        
        df_clean = self.df.copy()
        
        if strategy == 'drop':
            df_clean = df_clean.dropna()
            logger.info(f"Dropped rows with missing values. New shape: {df_clean.shape}")
        elif strategy == 'mean':
            numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_columns] = df_clean[numeric_columns].fillna(df_clean[numeric_columns].mean())
            logger.info("Filled numeric missing values with mean")
        elif strategy == 'median':
            numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_columns] = df_clean[numeric_columns].fillna(df_clean[numeric_columns].median())
            logger.info("Filled numeric missing values with median")
        elif strategy == 'mode':
            for column in df_clean.columns:
                if df_clean[column].dtype == 'object':
                    mode_value = df_clean[column].mode()[0] if not df_clean[column].mode().empty else 'Unknown'
                    df_clean[column] = df_clean[column].fillna(mode_value)
            logger.info("Filled categorical missing values with mode")
        
        self.df = df_clean
        return df_clean
    
    def handle_outliers(self, method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """
        Handle outliers in numerical columns
        
        Args:
            method: Method to detect outliers ('iqr', 'zscore')
            threshold: Threshold for outlier detection
        
        Returns:
            DataFrame with outliers handled
        """
        if self.df is None:
            self.load_data()
        
        df_clean = self.df.copy()
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        
        outliers_removed = 0
        
        for column in numeric_columns:
            if method == 'iqr':
                Q1 = df_clean[column].quantile(0.25)
                Q3 = df_clean[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers = (df_clean[column] < lower_bound) | (df_clean[column] > upper_bound)
            elif method == 'zscore':
                z_scores = np.abs((df_clean[column] - df_clean[column].mean()) / df_clean[column].std())
                outliers = z_scores > threshold
            
            outliers_removed += outliers.sum()
            df_clean = df_clean[~outliers]
        
        logger.info(f"Removed {outliers_removed} outlier rows. New shape: {df_clean.shape}")
        self.df = df_clean
        return df_clean
    
    def encode_categorical_variables(self, encoding_type: str = 'label') -> pd.DataFrame:
        """
        Encode categorical variables
        
        Args:
            encoding_type: Type of encoding ('label', 'onehot', 'both')
        
        Returns:
            DataFrame with encoded categorical variables
        """
        if self.df is None:
            self.load_data()
        
        df_encoded = self.df.copy()
        categorical_columns = df_encoded.select_dtypes(include=['object']).columns.tolist()
        
        # Remove Employee_ID from encoding
        if 'Employee_ID' in categorical_columns:
            categorical_columns.remove('Employee_ID')
        
        if encoding_type in ['label', 'both']:
            # Label encoding
            for column in categorical_columns:
                le = LabelEncoder()
                df_encoded[f'{column}_encoded'] = le.fit_transform(df_encoded[column])
                self.encoders[f'{column}_label'] = le
                logger.info(f"Label encoded {column}")
        
        if encoding_type in ['onehot', 'both']:
            # One-hot encoding
            for column in categorical_columns:
                dummies = pd.get_dummies(df_encoded[column], prefix=column)
                df_encoded = pd.concat([df_encoded, dummies], axis=1)
                logger.info(f"One-hot encoded {column}")
        
        self.df = df_encoded
        return df_encoded
    
    def create_features(self) -> pd.DataFrame:
        """
        Create additional features for better model performance
        
        Returns:
            DataFrame with new features
        """
        if self.df is None:
            self.load_data()
        
        df_features = self.df.copy()
        
        # Create interaction features
        if 'Age' in df_features.columns and 'Years_of_Experience' in df_features.columns:
            df_features['Age_Experience_Ratio'] = df_features['Age'] / (df_features['Years_of_Experience'] + 1)
        
        if 'Monthly_Working_Hours' in df_features.columns and 'Training_Hours_per_Year' in df_features.columns:
            df_features['Work_Training_Ratio'] = df_features['Monthly_Working_Hours'] * 12 / (df_features['Training_Hours_per_Year'] + 1)
        
        # Create performance categories (as numeric)
        if 'Performance_Rating' in df_features.columns:
            df_features['Performance_Category'] = pd.cut(
                df_features['Performance_Rating'], 
                bins=[0, 2, 3, 5], 
                labels=[0, 1, 2]  # Use numeric labels instead of strings
            )
            # Fill NaN values with 0 and convert to int
            df_features['Performance_Category'] = df_features['Performance_Category'].fillna(0).astype(int)
        
        # Create experience categories (as numeric)
        if 'Years_of_Experience' in df_features.columns:
            df_features['Experience_Category'] = pd.cut(
                df_features['Years_of_Experience'],
                bins=[0, 5, 15, 50],
                labels=[0, 1, 2]  # Use numeric labels instead of strings
            )
            # Fill NaN values with 0 and convert to int
            df_features['Experience_Category'] = df_features['Experience_Category'].fillna(0).astype(int)
        
        logger.info("Created additional features")
        self.df = df_features
        return df_features
    
    def prepare_features_and_targets(self, target_columns: List[str] = ['Attrition', 'Performance_Rating']) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare features and target variables for modeling
        
        Args:
            target_columns: List of target column names
        
        Returns:
            Tuple of (features_df, attrition_target, performance_target)
        """
        if self.df is None:
            self.load_data()
        
        # Define the original feature columns (excluding targets and ID)
        original_features = [
            'Age', 'Department', 'Years_of_Experience', 'Monthly_Working_Hours', 
            'Training_Hours_per_Year', 'Job_Satisfaction_Level', 'Promotion_in_Last_2_Years'
        ]
        
        # Add any engineered features that don't contain target information
        engineered_features = [
            'Age_Experience_Ratio', 'Work_Training_Ratio', 
            'Experience_Category'  # Removed Performance_Category to avoid data leakage
        ]
        
        # Combine all feature columns
        self.feature_columns = original_features + engineered_features
        
        # Filter to only include columns that exist in the dataframe
        self.feature_columns = [col for col in self.feature_columns if col in self.df.columns]
        
        # Debug: Print feature columns
        logger.info(f"Selected feature columns: {self.feature_columns}")
        
        # Prepare features - ensure all are numeric
        X = self.df[self.feature_columns].copy()
        
        # Convert all columns to numeric
        for col in X.columns:
            if X[col].dtype == 'object':
                # Use label encoding for categorical columns
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.encoders[f'{col}_label'] = le
            elif not pd.api.types.is_numeric_dtype(X[col]):
                # Convert to numeric if possible
                X[col] = pd.to_numeric(X[col], errors='coerce')
        
        # Handle any NaN values
        X = X.fillna(0)
        
        # Prepare targets
        y_attrition = None
        y_performance = None
        
        if 'Attrition' in self.df.columns:
            y_attrition = (self.df['Attrition'] == 'Yes').astype(int)
        
        if 'Performance_Rating' in self.df.columns:
            y_performance = self.df['Performance_Rating']
        
        self.processed_df = X
        self.target_columns = target_columns
        
        logger.info(f"Prepared {X.shape[1]} features for modeling")
        logger.info(f"Feature names: {list(X.columns)}")
        return X, y_attrition, y_performance
    
    def split_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, 
                   random_state: int = 42, stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of test set
            random_state: Random state for reproducibility
            stratify: Whether to stratify the split
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, 
            stratify=stratify_param
        )
        
        logger.info(f"Data split: Train {X_train.shape[0]} samples, Test {X_test.shape[0]} samples")
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                      method: str = 'standard') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Scale features for better model performance
        
        Args:
            X_train: Training features
            X_test: Test features
            method: Scaling method ('standard', 'minmax')
        
        Returns:
            Tuple of (scaled_X_train, scaled_X_test)
        """
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError("Method must be 'standard' or 'minmax'")
        
        # Fit on training data and transform both train and test
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        
        self.scalers['feature_scaler'] = scaler
        logger.info(f"Features scaled using {method} scaling")
        
        return X_train_scaled, X_test_scaled
    
    def get_processed_data(self) -> pd.DataFrame:
        """
        Get the final processed dataset
        
        Returns:
            Processed DataFrame
        """
        if self.processed_df is None:
            raise ValueError("Data not processed yet. Run prepare_features_and_targets first.")
        
        return self.processed_df
    
    def save_processed_data(self, filepath: str) -> None:
        """
        Save processed data to CSV
        
        Args:
            filepath: Path to save the processed data
        """
        if self.processed_df is None:
            raise ValueError("No processed data to save")
        
        self.processed_df.to_csv(filepath, index=False)
        logger.info(f"Processed data saved to {filepath}")
    
    def get_feature_importance_data(self) -> Dict[str, Any]:
        """
        Get data for feature importance analysis
        
        Returns:
            Dictionary with feature information
        """
        if self.processed_df is None:
            raise ValueError("Data not processed yet")
        
        return {
            'feature_columns': self.feature_columns,
            'feature_count': len(self.feature_columns),
            'categorical_encoders': list(self.encoders.keys()),
            'scalers': list(self.scalers.keys())
        }
