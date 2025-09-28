# Employee Attrition Prediction System

A comprehensive machine learning system for predicting employee attrition using advanced algorithms and business impact analysis.

## Overview

This project implements a complete employee attrition prediction pipeline with multiple machine learning algorithms, comprehensive feature engineering, and business impact analysis. The system provides actionable insights for HR decision-making and retention strategies.

## Dataset

The system uses employee data with the following features:
- Employee_ID: Unique identifier
- Age: Employee age
- Department: Department (Sales, Tech, Operations, HR, Finance)
- Years_of_Experience: Years of work experience
- Monthly_Working_Hours: Average monthly working hours
- Training_Hours_per_Year: Annual training hours
- Performance_Rating: Performance rating (1-5)
- Job_Satisfaction_Level: Satisfaction level (Low/Medium/High)
- Promotion_in_Last_2_Years: Promotion status (Yes/No)
- Attrition: Target variable (Yes/No)

## Features

### Advanced Machine Learning Models
- Random Forest with balanced class weights
- XGBoost with gradient boosting
- LightGBM for fast training
- Support Vector Machines (Linear, RBF, Polynomial)
- Logistic Regression
- Ensemble voting classifier

### Feature Engineering
- Experience-to-age ratio
- Training-to-performance ratio
- Overworked indicator
- High performer classification
- Risk profile scoring
- Satisfaction score mapping

### Business Impact Analysis
- ROI calculations
- Employee retention metrics
- Cost-benefit analysis
- Savings projections

### Comprehensive Visualizations
- Individual model performance analysis
- Group model comparisons
- Feature correlation analysis
- Prediction confidence distributions
- Business impact dashboard

## Project Structure

```
aiml/
├── data/
│   ├── raw/
│   │   └── Employee_Performance_Retention.csv
│   └── processed/
│       └── cleaned_data.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── random_forest.py
│   │   ├── svm.py
│   │   └── xgboost_model.py
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── plots.py
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py
│       └── helpers.py
├── notebooks/
│   └── Employee_Analysis_Main.ipynb
├── models/
│   ├── random_forest_classifier.pkl
│   ├── svm_linear.pkl
│   ├── svm_rbf.pkl
│   ├── svm_scaler.pkl
│   └── xgboost_model.pkl
├── results/
│   ├── visualizations/
│   │   ├── eda_dashboard.png
│   │   ├── model_performance_comparison.png
│   │   └── roc_curves_comparison.png
│   ├── reports/
│   │   └── model_comparison.csv
│   ├── individual_model_performance.png
│   ├── group_model_comparison.png
│   ├── feature_correlation_analysis.png
│   ├── prediction_percentage_analysis.png
│   └── comprehensive_dashboard.png
├── tests/
│   └── test_models.py
├── requirements.txt
├── run_analysis.py
└── README.md
```

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the complete analysis:
```bash
python run_analysis.py
```

This will:
- Load and preprocess the data
- Train all machine learning models
- Generate comprehensive visualizations
- Calculate business impact metrics
- Create detailed performance reports

## Results

### Model Performance
- Best Model: Random Forest with 79.8% accuracy
- Multiple algorithms tested and compared
- Comprehensive evaluation metrics
- Feature importance analysis

### Business Impact
- ROI: 14,620% with significant cost savings
- Employee retention insights
- Risk assessment capabilities
- Actionable recommendations

## Requirements

- Python 3.8+
- See requirements.txt for detailed dependencies

## Author

Machine Learning Engineer - Employee Analytics Project