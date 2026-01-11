import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_processing import data_cleaning_and_processing, feature_engineering, detect_and_remove_outliers
from src.visualization import data_analysis
from src.models import model_fitting

pd.set_option('display.max_columns', None)
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def main():
    """Run the complete housing price prediction pipeline"""

    housing = pd.read_csv("data/raw/Housing.csv")
    print(f"Dataset loaded: {housing.shape[0]} rows, {housing.shape[1]} columns\n")

    cleaned_data = data_cleaning_and_processing(housing)
    cleaned_data.to_csv("data/processed/housing_cleaned.csv", index=False)

    data_no_outliers = detect_and_remove_outliers(cleaned_data, iqr_multiplier=1.1)
    data_no_outliers.to_csv("data/processed/housing_no_outliers.csv", index=False)

    engineered_data = feature_engineering(data_no_outliers)
    engineered_data.to_csv("data/processed/housing_engineered.csv", index=False)


    analyzed_data = data_analysis(engineered_data, output_dir='reports/figures')

    ml_results = model_fitting(analyzed_data, output_dir='reports/figures')

    # Save model results - Comprehensive CSV
    results_summary = pd.DataFrame({
        'Model': ['Linear Regression', 'Lasso Regression', 'Ridge Regression', 'Decision Tree'],
        'Train R^2': [
            ml_results['linear_regression']['train_r2'],
            ml_results['lasso_regression']['train_r2'],
            ml_results['ridge_regression']['train_r2'],
            ml_results['decision_tree']['train_r2']
        ],
        'Test R^2': [
            ml_results['linear_regression']['test_r2'],
            ml_results['lasso_regression']['test_r2'],
            ml_results['ridge_regression']['test_r2'],
            ml_results['decision_tree']['test_r2']
        ],
        'Train RMSE': [
            ml_results['linear_regression']['train_rmse'],
            ml_results['lasso_regression']['train_rmse'],
            ml_results['ridge_regression']['train_rmse'],
            ml_results['decision_tree']['train_rmse']
        ],
        'Test RMSE': [
            ml_results['linear_regression']['test_rmse'],
            ml_results['lasso_regression']['test_rmse'],
            ml_results['ridge_regression']['test_rmse'],
            ml_results['decision_tree']['test_rmse']
        ],
        'Train MAE': [
            ml_results['linear_regression']['train_mae'],
            ml_results['lasso_regression']['train_mae'],
            ml_results['ridge_regression']['train_mae'],
            ml_results['decision_tree']['train_mae']
        ],
        'Test MAE': [
            ml_results['linear_regression']['test_mae'],
            ml_results['lasso_regression']['test_mae'],
            ml_results['ridge_regression']['test_mae'],
            ml_results['decision_tree']['test_mae']
        ],
        'Overfitting (R^2 diff)': [
            ml_results['linear_regression']['train_r2'] - ml_results['linear_regression']['test_r2'],
            ml_results['lasso_regression']['train_r2'] - ml_results['lasso_regression']['test_r2'],
            ml_results['ridge_regression']['train_r2'] - ml_results['ridge_regression']['test_r2'],
            ml_results['decision_tree']['train_r2'] - ml_results['decision_tree']['test_r2']
        ]
    })

    results_summary.to_csv("reports/results/model_performance.csv", index=False)

    # Save detailed TXT report
    with open("reports/results/model_performance_report.txt", "w") as f:
        
        f.write("HOUSING PRICE PREDICTION - MODEL PERFORMANCE REPORT\n")

        f.write("MODELS EVALUATED:\n")
        f.write("1. Linear Regression (Baseline)\n")
        f.write("2. Lasso Regression (L1 Regularization, alpha=1000)\n")
        f.write("3. Ridge Regression (L2 Regularization, alpha=1000)\n")
        f.write("4. Decision Tree Regressor (Non-linear model)\n\n")

        
        f.write("DETAILED PERFORMANCE METRICS\n")

        models = [
            ('Linear Regression', 'linear_regression'),
            ('Lasso Regression', 'lasso_regression'),
            ('Ridge Regression', 'ridge_regression'),
            ('Decision Tree Regressor', 'decision_tree')
        ]

        for i, (model_name, model_key) in enumerate(models, 1):
            result = ml_results[model_key]
            f.write(f"{i}. {model_name.upper()}\n")
            f.write(f"   Training Performance:\n")
            f.write(f"      R^2 Score: {result['train_r2']:.6f} ({result['train_r2']*100:.2f}% variance explained)\n")
            f.write(f"      RMSE:     {result['train_rmse']:,.2f}\n")
            f.write(f"      MAE:      {result['train_mae']:,.2f}\n\n")
            f.write(f"   Test Performance:\n")
            f.write(f"      R^2 Score: {result['test_r2']:.6f} ({result['test_r2']*100:.2f}% variance explained)\n")
            f.write(f"      RMSE:     {result['test_rmse']:,.2f}\n")
            f.write(f"      MAE:      {result['test_mae']:,.2f}\n\n")

            overfitting = result['train_r2'] - result['test_r2']
            f.write(f"   Overfitting Analysis:\n")
            f.write(f"      R^2 Difference (Train - Test): {overfitting:.6f}\n")
            if overfitting < 0.05:
                f.write(f"      Status: Good generalization\n")
            elif overfitting < 0.15:
                f.write(f"      Status: Moderate overfitting\n")
            else:
                f.write(f"      Status: High overfitting detected\n")
            f.write("\n")

            # Top 5 most important features
            f.write(f"   Top 5 Most Important Features:\n")
            importance_df = result['feature_importance'].head(5)

            # Handle different column names (Coefficient for linear models, Importance for tree)
            importance_col = 'Importance' if 'Importance' in importance_df.columns else 'Coefficient'

            for idx, row in importance_df.iterrows():
                f.write(f"      {row['Feature']:20s}: {abs(row[importance_col]):>10.4f}\n")
            f.write("\n")

        
        f.write("MODEL RANKING (by Test R^2 Score)\n")

        ranking = results_summary.sort_values('Test R^2', ascending=False)
        for rank, (idx, row) in enumerate(ranking.iterrows(), 1):
            symbol = "I" if rank == 1 else "II" if rank == 2 else "III" if rank == 3 else "  "
            f.write(f"{symbol} Rank {rank}: {row['Model']:25s} | Test R^2: {row['Test R^2']:.6f} | Test RMSE: {row['Test RMSE']:>12,.2f}\n")

        f.write("BEST MODEL SELECTION\n")
        f.write(f"Best Model: {ml_results['best_model']}\n")

        model_map = {
            'Linear Regression': 'linear_regression',
            'Lasso Regression': 'lasso_regression',
            'Ridge Regression': 'ridge_regression',
            'Decision Tree Regressor': 'decision_tree'
        }
        best_model_key = model_map[ml_results['best_model']]
        best = ml_results[best_model_key]

        f.write(f"Test R^2 Score: {best['test_r2']:.6f} ({best['test_r2']*100:.2f}% variance explained)\n")
        f.write(f"Test RMSE: {best['test_rmse']:,.2f}\n")
        f.write(f"Test MAE: {best['test_mae']:,.2f}\n")

    print("Model performance CSV saved to reports/results/model_performance.csv")
    print("Detailed report saved to reports/results/model_performance_report.txt")

    print(f"  Best Model: {ml_results['best_model']}")

    # Map model names to result keys
    model_map = {
        'Linear Regression': 'linear_regression',
        'Lasso Regression': 'lasso_regression',
        'Ridge Regression': 'ridge_regression',
        'Decision Tree Regressor': 'decision_tree'
    }

    best_model_key = model_map[ml_results['best_model']]
    best_r2 = ml_results[best_model_key]['test_r2']
    best_rmse = ml_results[best_model_key]['test_rmse']

    print(f"Test R^2 Score: {best_r2:.4f} ({best_r2*100:.2f}% variance explained)")
    print(f"Test RMSE: {best_rmse:,.2f}")


if __name__ == "__main__":
    main()
