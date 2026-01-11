# Team Contributions

This document outlines the contributions of each team member to the Housing Price Prediction project.

---

## Project Team

| Team Member | Primary Role | Model Responsibility |
|-------------|--------------|---------------------|
| Giorgi Jorjikia | Data Processing & Linear Regression | Linear Regression Model |
| Sandro Shubtidze | Feature Engineering & Lasso Regression | Lasso Regression Model |
| Giga Goriashvili | Data Visualization & Ridge Regression | Ridge Regression Model |
| Erekle Bagrationi | Model Evaluation & Decision Tree | Decision Tree Regressor |

---

## Detailed Contributions

### Giorgi Jorjikia - Data Processing & Linear Regression

#### Primary Responsibilities:
- **Data Cleaning and Processing**
  - Implemented `data_cleaning_and_processing()` function
  - Handled missing value checks
  - Converted yes/no columns to boolean values
  - Created furnishing level encoding (unfurnished: 0, semi-furnished: 1, furnished: 2)
  - Ensured data type consistency across all columns

- **Linear Regression Model**
  - Implemented Linear Regression model as baseline
  - Performed train/test split (80/20)
  - Calculated performance metrics (R², MSE, RMSE, MAE)
  - Analyzed feature coefficients
  - Created actual vs predicted visualization for Linear Regression

#### Files Contributed:
- `src/data_processing.py` (data cleaning functions)
- `src/models.py` (Linear Regression implementation - Section 3)
- Documentation for data cleaning process

#### Key Achievements:
- Successfully cleaned 545 rows of data with zero missing values
- Linear Regression Test R² Score: ~0.65-0.70
- Identified top 5 most important features by coefficient magnitude

---

### Sandro Shubtidze - Feature Engineering & Lasso Regression

#### Primary Responsibilities:
- **Feature Engineering**
  - Implemented `feature_engineering()` function
  - Created `total_rooms` feature (bedrooms + bathrooms)
  - Developed `bath_bed_ratio` metric
  - Created `has_parking` binary indicator
  - Designed `luxury_score` composite metric (0-10 scale)
  - Implemented `house_size_category` classification

- **Lasso Regression Model**
  - Implemented Lasso Regression with L1 regularization (alpha=1000)
  - Analyzed feature selection through coefficient shrinkage
  - Identified features eliminated by Lasso (zero coefficients)
  - Compared regularization effects with other models
  - Created feature importance visualization for Lasso

#### Files Contributed:
- `src/data_processing.py` (feature engineering functions)
- `src/models.py` (Lasso Regression implementation - Section 5)
- Feature engineering documentation

#### Key Achievements:
- Successfully engineered 5 new meaningful features
- Lasso Regression Test R² Score: ~0.65-0.70
- Identified X features eliminated through L1 regularization
- Enhanced model interpretability through feature selection

---

### Giga Goriashvili - Data Visualization & Ridge Regression

#### Primary Responsibilities:
- **Data Analysis and Visualization**
  - Implemented `data_analysis()` function
  - Created correlation heatmap for all numerical features
  - Developed distribution plots (histograms + KDE) for 9 key features
  - Generated box plots for outlier detection
  - Created scatter plots with trend lines and R² values
  - Designed pair plots for multivariate analysis
  - Built violin plots for categorical comparisons
  - Created pie charts for distribution analysis

- **Ridge Regression Model**
  - Implemented Ridge Regression with L2 regularization (alpha=100)
  - Analyzed regularization effects on coefficient stability
  - Compared Ridge performance with Lasso and Linear Regression
  - Evaluated generalization capability
  - Created residual plot for Ridge Regression

#### Files Contributed:
- `src/visualization.py` (complete visualization module)
- `src/models.py` (Ridge Regression implementation - Section 6)
- Generated 7 EDA visualizations in `reports/figures/`

#### Key Achievements:
- Created 11 comprehensive visualizations for EDA and model evaluation
- Ridge Regression Test R² Score: ~0.65-0.70
- Identified top 5 features correlated with price
- Visualized model performance across all algorithms

---

### Erekle Bagrationi - Model Evaluation & Decision Tree

#### Primary Responsibilities:
- **Outlier Detection and Removal**
  - Implemented `detect_and_remove_outliers()` function
  - Applied IQR method with 1.1 multiplier
  - Identified outliers in price, area, and bath_bed_ratio
  - Reduced dataset from 545 to ~490-520 rows
  - Documented outlier removal impact

- **Decision Tree Regressor Model**
  - Implemented Decision Tree Regressor (max_depth=5, min_samples_split=20)
  - Analyzed non-linear relationships in data
  - Calculated feature importance scores
  - Evaluated overfitting vs generalization trade-off
  - Created feature importance visualization for Decision Tree

- **Model Comparison and Evaluation**
  - Implemented comprehensive model comparison (Section 7)
  - Created performance comparison table for all 4 models
  - Performed overfitting analysis (Train R² - Test R²)
  - Identified best performing model
  - Generated model comparison visualizations

- **Results Documentation**
  - Created `model_performance.csv` summary
  - Wrote detailed `model_performance_report.txt`
  - Documented best model selection criteria
  - Compiled final results and recommendations

#### Files Contributed:
- `src/data_processing.py` (outlier detection functions)
- `src/models.py` (Decision Tree implementation - Section 4, Model Comparison - Sections 7-8)
- `main.py` (pipeline integration and results saving)
- `reports/results/model_performance.csv`
- `reports/results/model_performance_report.txt`

#### Key Achievements:
- Successfully removed outliers using statistical methods
- Decision Tree Test R² Score: ~0.60-0.68
- Completed comprehensive 4-model comparison
- Identified best model with lowest overfitting
- Generated final project report and results

---

## Shared Contributions

### All Team Members Contributed To:
- Project planning and design discussions
- Code review and quality assurance
- Testing and debugging
- Documentation review
- README.md development
- Project repository organization

---
