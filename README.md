# Housing Price Prediction

**Data Science with Python - Final Project**

A comprehensive machine learning project for predicting housing prices using Linear Regression and Decision Tree Regressor models.

## Project Overview

This project demonstrates the complete data science workflow:
- Data cleaning and preprocessing
- Feature engineering
- Exploratory data analysis (EDA)
- Machine learning model implementation and comparison

**Dataset**: Housing price data with features including area, bedrooms, bathrooms, amenities, and location attributes.

**Models**: Linear Regression, Decision Tree Regressor

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

1. Clone the repository (or extract the project folder)

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Project

Execute the main pipeline:
```bash
python main.py
```

This will:
- Load and clean the data
- Detect and remove outliers using IQR method
- Engineer new features
- Generate EDA visualizations
- Train and evaluate ML models
- Save all results to the `reports/` directory

## Project Structure

```
DSFinal/
|-- data/
|   |-- raw/              # Original dataset
|   +-- processed/        # Cleaned and engineered data
|-- src/
|   |-- __init__.py
|   |-- data_processing.py    # Data cleaning & feature engineering
|   |-- visualization.py      # EDA functions
|   +-- models.py            # ML model implementations
|-- reports/
|   |-- figures/         # Generated visualizations
|   +-- results/         # Model performance metrics
|-- main.py              # Main execution script
|-- requirements.txt     # Project dependencies
+-- README.md
```

## Features

### Data Processing
- Missing value handling
- Boolean encoding (yes/no → True/False)
- Ordinal encoding for furnishing status
- Outlier detection and removal using IQR (Interquartile Range) method

### Feature Engineering
- **total_rooms**: Sum of bedrooms and bathrooms
- **bath_bed_ratio**: Bathrooms per bedroom
- **has_parking**: Binary parking availability
- **luxury_score**: Aggregate amenity score
- **house_size_category**: Area-based categorization

### Exploratory Data Analysis
8 different visualization types:
1. Correlation heatmap
2. Distribution plots (histograms + KDE)
3. Box plots for outlier detection
4. Scatter plots with trend lines
5. Pair plot for multivariate analysis
6. Violin plots
7. Pie charts

### Machine Learning Models
- **Linear Regression**: Baseline linear model
- **Lasso Regression**: L1 regularization model
- **Ridge Regression**: L2 regularization model
- **Decision Tree Regressor**: Non-linear ensemble model

**Evaluation Metrics**:
- R^2 Score (coefficient of determination)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)

## Results

Results are saved to:
- `reports/figures/*.png` - All visualizations
- `reports/results/model_performance.csv` - Model comparison metrics
- `reports/results/model_performance_report.txt` - Detailed performance report
- `data/processed/housing_cleaned.csv` - Cleaned dataset
- `data/processed/housing_no_outliers.csv` - Dataset with outliers removed
- `data/processed/housing_engineered.csv` - Final dataset with engineered features

## Acknowledgments

- Dataset sources
- scikit-learn, pandas, and matplotlib communities
