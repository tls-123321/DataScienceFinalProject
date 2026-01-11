from pandas import DataFrame
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def model_fitting(housing_data: DataFrame, output_dir: str = 'reports/figures'):
    """
    Implement and compare machine learning models for price prediction

    :param housing_data: Housing dataframe with engineered features
    :param output_dir: Directory to save visualizations
    :return: Dictionary containing trained models and evaluation results
    """
    print("MACHINE LEARNING IMPLEMENTATION")

    # 1. FEATURE SELECTION
    print("\n### 1. FEATURE SELECTION ###\n")

    # Select features for modeling
    feature_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking',
                    'mainroad', 'guestroom', 'basement', 'hotwaterheating',
                    'airconditioning', 'prefarea', 'furnishinglevel',
                    'total_rooms', 'bath_bed_ratio', 'has_parking', 'luxury_score']

    X = housing_data[feature_cols].copy()
    y = housing_data['price'].copy()

    # Convert boolean columns to integers for modeling
    bool_cols = X.select_dtypes(include=['bool']).columns
    X[bool_cols] = X[bool_cols].astype(int)

    print(f"Selected Features ({len(feature_cols)}):")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i}. {col}")

    print(f"\nTarget Variable: price")
    print(f"Dataset Shape: {X.shape}")
    print(f"  - Samples: {X.shape[0]}")
    print(f"  - Features: {X.shape[1]}")

    #2. TRAIN/TEST SPLIT
    print("\n### 2. TRAIN/TEST SPLIT ###\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training set size: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Test set size: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    print(f"Random state: 42 (for reproducibility)")

    #3. MODEL 1: LINEAR REGRESSION
    print("\n### 3. MODEL 1: LINEAR REGRESSION ###\n")

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    y_train_pred_lr = lr_model.predict(X_train)
    y_test_pred_lr = lr_model.predict(X_test)

    lr_train_r2 = r2_score(y_train, y_train_pred_lr)
    lr_test_r2 = r2_score(y_test, y_test_pred_lr)
    lr_train_mse = mean_squared_error(y_train, y_train_pred_lr)
    lr_test_mse = mean_squared_error(y_test, y_test_pred_lr)
    lr_train_rmse = np.sqrt(lr_train_mse)
    lr_test_rmse = np.sqrt(lr_test_mse)
    lr_train_mae = mean_absolute_error(y_train, y_train_pred_lr)
    lr_test_mae = mean_absolute_error(y_test, y_test_pred_lr)

    print("Linear Regression - Training Set Performance:")
    print(f"  R^2 Score: {lr_train_r2:.4f}")
    print(f"  MSE: {lr_train_mse:,.2f}")
    print(f"  RMSE: {lr_train_rmse:,.2f}")
    print(f"  MAE: {lr_train_mae:,.2f}")

    print("\nLinear Regression - Test Set Performance:")
    print(f"  R^2 Score: {lr_test_r2:.4f}")
    print(f"  MSE: {lr_test_mse:,.2f}")
    print(f"  RMSE: {lr_test_rmse:,.2f}")
    print(f"  MAE: {lr_test_mae:,.2f}")

    feature_importance_lr = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': lr_model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)

    print("\nTop 5 Most Important Features (by coefficient magnitude):")
    for idx, row in feature_importance_lr.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Coefficient']:,.2f}")

    #4. MODEL 2: DECISION TREE REGRESSOR
    print("\n### 4. MODEL 2: DECISION TREE REGRESSOR ###\n")

    dt_model = DecisionTreeRegressor(random_state=42, max_depth=5, min_samples_split=20)
    dt_model.fit(X_train, y_train)

    y_train_pred_dt = dt_model.predict(X_train)
    y_test_pred_dt = dt_model.predict(X_test)

    dt_train_r2 = r2_score(y_train, y_train_pred_dt)
    dt_test_r2 = r2_score(y_test, y_test_pred_dt)
    dt_train_mse = mean_squared_error(y_train, y_train_pred_dt)
    dt_test_mse = mean_squared_error(y_test, y_test_pred_dt)
    dt_train_rmse = np.sqrt(dt_train_mse)
    dt_test_rmse = np.sqrt(dt_test_mse)
    dt_train_mae = mean_absolute_error(y_train, y_train_pred_dt)
    dt_test_mae = mean_absolute_error(y_test, y_test_pred_dt)

    print("Decision Tree Regressor - Training Set Performance:")
    print(f"  R^2 Score: {dt_train_r2:.4f}")
    print(f"  MSE: {dt_train_mse:,.2f}")
    print(f"  RMSE: {dt_train_rmse:,.2f}")
    print(f"  MAE: {dt_train_mae:,.2f}")

    print("\nDecision Tree Regressor - Test Set Performance:")
    print(f"  R^2 Score: {dt_test_r2:.4f}")
    print(f"  MSE: {dt_test_mse:,.2f}")
    print(f"  RMSE: {dt_test_rmse:,.2f}")
    print(f"  MAE: {dt_test_mae:,.2f}")

    print(f"\nModel Parameters:")
    print(f"  Max Depth: {dt_model.max_depth}")
    print(f"  Min Samples Split: {dt_model.min_samples_split}")

    feature_importance_dt = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': dt_model.feature_importances_
    }).sort_values('Importance', ascending=False)

    print("\nTop 5 Most Important Features (by importance score):")
    for idx, row in feature_importance_dt.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Importance']:.4f}")

    #5. MODEL 3: LASSO REGRESSION
    print("\n### 5. MODEL 3: LASSO REGRESSION ###\n")

    lasso_model = Lasso(alpha=1000, random_state=42, max_iter=10000)
    lasso_model.fit(X_train, y_train)

    y_train_pred_lasso = lasso_model.predict(X_train)
    y_test_pred_lasso = lasso_model.predict(X_test)

    lasso_train_r2 = r2_score(y_train, y_train_pred_lasso)
    lasso_test_r2 = r2_score(y_test, y_test_pred_lasso)
    lasso_train_mse = mean_squared_error(y_train, y_train_pred_lasso)
    lasso_test_mse = mean_squared_error(y_test, y_test_pred_lasso)
    lasso_train_rmse = np.sqrt(lasso_train_mse)
    lasso_test_rmse = np.sqrt(lasso_test_mse)
    lasso_train_mae = mean_absolute_error(y_train, y_train_pred_lasso)
    lasso_test_mae = mean_absolute_error(y_test, y_test_pred_lasso)

    print("Lasso Regression - Training Set Performance:")
    print(f"  R^2 Score: {lasso_train_r2:.4f}")
    print(f"  MSE: {lasso_train_mse:,.2f}")
    print(f"  RMSE: {lasso_train_rmse:,.2f}")
    print(f"  MAE: {lasso_train_mae:,.2f}")

    print("\nLasso Regression - Test Set Performance:")
    print(f"  R^2 Score: {lasso_test_r2:.4f}")
    print(f"  MSE: {lasso_test_mse:,.2f}")
    print(f"  RMSE: {lasso_test_rmse:,.2f}")
    print(f"  MAE: {lasso_test_mae:,.2f}")

    print(f"\nModel Parameters:")
    print(f"  Alpha (Regularization): {lasso_model.alpha}")

    feature_importance_lasso = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': lasso_model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)

    print("\nTop 5 Most Important Features (by coefficient magnitude):")
    for idx, row in feature_importance_lasso.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Coefficient']:,.2f}")

    # Count features with zero coefficients (features eliminated by Lasso)
    zero_coefs = (lasso_model.coef_ == 0).sum()
    print(f"\nFeatures eliminated by Lasso (zero coefficients): {zero_coefs}/{len(feature_cols)}")

    #6. MODEL 4: RIDGE REGRESSION
    print("\n### 6. MODEL 4: RIDGE REGRESSION ###\n")

    ridge_model = Ridge(alpha=100, random_state=42, max_iter=10000)
    ridge_model.fit(X_train, y_train)

    y_train_pred_ridge = ridge_model.predict(X_train)
    y_test_pred_ridge = ridge_model.predict(X_test)

    ridge_train_r2 = r2_score(y_train, y_train_pred_ridge)
    ridge_test_r2 = r2_score(y_test, y_test_pred_ridge)
    ridge_train_mse = mean_squared_error(y_train, y_train_pred_ridge)
    ridge_test_mse = mean_squared_error(y_test, y_test_pred_ridge)
    ridge_train_rmse = np.sqrt(ridge_train_mse)
    ridge_test_rmse = np.sqrt(ridge_test_mse)
    ridge_train_mae = mean_absolute_error(y_train, y_train_pred_ridge)
    ridge_test_mae = mean_absolute_error(y_test, y_test_pred_ridge)

    print("Ridge Regression - Training Set Performance:")
    print(f"  R^2 Score: {ridge_train_r2:.4f}")
    print(f"  MSE: {ridge_train_mse:,.2f}")
    print(f"  RMSE: {ridge_train_rmse:,.2f}")
    print(f"  MAE: {ridge_train_mae:,.2f}")

    print("\nRidge Regression - Test Set Performance:")
    print(f"  R^2 Score: {ridge_test_r2:.4f}")
    print(f"  MSE: {ridge_test_mse:,.2f}")
    print(f"  RMSE: {ridge_test_rmse:,.2f}")
    print(f"  MAE: {ridge_test_mae:,.2f}")

    print(f"\nModel Parameters:")
    print(f"  Alpha (Regularization): {ridge_model.alpha}")

    feature_importance_ridge = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': ridge_model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)

    print("\nTop 5 Most Important Features (by coefficient magnitude):")
    for idx, row in feature_importance_ridge.head(5).iterrows():
        print(f"  {row['Feature']}: {row['Coefficient']:,.2f}")

    # 7. MODEL COMPARISON
    print("\n### 7. MODEL COMPARISON ###\n")

    comparison_df = pd.DataFrame({
        'Metric': ['R^2 Score', 'MSE', 'RMSE', 'MAE'],
        'Linear Regression (Train)': [lr_train_r2, lr_train_mse, lr_train_rmse, lr_train_mae],
        'Linear Regression (Test)': [lr_test_r2, lr_test_mse, lr_test_rmse, lr_test_mae],
        'Lasso (Train)': [lasso_train_r2, lasso_train_mse, lasso_train_rmse, lasso_train_mae],
        'Lasso (Test)': [lasso_test_r2, lasso_test_mse, lasso_test_rmse, lasso_test_mae],
        'Ridge (Train)': [ridge_train_r2, ridge_train_mse, ridge_train_rmse, ridge_train_mae],
        'Ridge (Test)': [ridge_test_r2, ridge_test_mse, ridge_test_rmse, ridge_test_mae],
        'Decision Tree (Train)': [dt_train_r2, dt_train_mse, dt_train_rmse, dt_train_mae],
        'Decision Tree (Test)': [dt_test_r2, dt_test_mse, dt_test_rmse, dt_test_mae]
    })

    print("Performance Comparison:")
    print(comparison_df.to_string(index=False))

    #8. BEST MODEL SELECTION
    print("\n### 8. BEST MODEL SELECTION ###\n")

    # Compare all 4 models based on test R^2 score
    models_r2 = {
        'Linear Regression': lr_test_r2,
        'Lasso Regression': lasso_test_r2,
        'Ridge Regression': ridge_test_r2,
        'Decision Tree Regressor': dt_test_r2
    }

    models_rmse = {
        'Linear Regression': lr_test_rmse,
        'Lasso Regression': lasso_test_rmse,
        'Ridge Regression': ridge_test_rmse,
        'Decision Tree Regressor': dt_test_rmse
    }

    # Find best model (highest R^2)
    best_model_name = max(models_r2, key=models_r2.get)
    best_r2 = models_r2[best_model_name]
    best_rmse = models_rmse[best_model_name]

    print(f"Best Model: {best_model_name}")
    print(f"  Test R^2 Score: {best_r2:.4f} ({best_r2*100:.2f}% variance explained)")
    print(f"  Test RMSE: {best_rmse:,.2f}")

    print("\nAll Models Test R^2 Scores (ranked):")
    for i, (model, r2) in enumerate(sorted(models_r2.items(), key=lambda x: x[1], reverse=True), 1):
        print(f"  {i}. {model}: {r2:.4f}")

    # Overfitting analysis for all models
    overfitting_lr = lr_train_r2 - lr_test_r2
    overfitting_lasso = lasso_train_r2 - lasso_test_r2
    overfitting_ridge = ridge_train_r2 - ridge_test_r2
    overfitting_dt = dt_train_r2 - dt_test_r2

    print("\nOverfitting Analysis (Train R^2 - Test R^2):")
    print(f"  Linear Regression: {overfitting_lr:.4f}")
    print(f"  Lasso Regression: {overfitting_lasso:.4f}")
    print(f"  Ridge Regression: {overfitting_ridge:.4f}")
    print(f"  Decision Tree: {overfitting_dt:.4f}")

    overfitting_values = {
        'Linear Regression': overfitting_lr,
        'Lasso Regression': overfitting_lasso,
        'Ridge Regression': overfitting_ridge,
        'Decision Tree': overfitting_dt
    }
    least_overfitting = min(overfitting_values, key=overfitting_values.get)
    print(f"  → {least_overfitting} shows least overfitting ({overfitting_values[least_overfitting]:.4f})")

    #9. VISUALIZATIONS
    print("\n### 9. CREATING MODEL VISUALIZATIONS ###\n")

    # Visualization 1: Actual vs Predicted (All 4 Models)
    print("Creating Visualization 1: Actual vs Predicted Prices (All Models)")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.ravel()

    model_data = [
        (y_test_pred_lr, lr_test_r2, 'Linear Regression', 'blue'),
        (y_test_pred_lasso, lasso_test_r2, 'Lasso Regression', 'purple'),
        (y_test_pred_ridge, ridge_test_r2, 'Ridge Regression', 'orange'),
        (y_test_pred_dt, dt_test_r2, 'Decision Tree', 'green')
    ]

    for idx, (y_pred, r2, name, color) in enumerate(model_data):
        axes[idx].scatter(y_test, y_pred, alpha=0.6, color=color, edgecolors='black')
        axes[idx].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                      'r--', lw=2, label='Perfect Prediction')
        axes[idx].set_xlabel('Actual Price', fontsize=12)
        axes[idx].set_ylabel('Predicted Price', fontsize=12)
        axes[idx].set_title(f'{name}\nR^2 = {r2:.4f}', fontsize=14, fontweight='bold')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved as 'actual_vs_predicted.png'\n")

    # Visualization 2: Residual Plots (All 4 Models)
    print("Creating Visualization 2: Residual Plots (All Models)")
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.ravel()

    residual_data = [
        (y_test_pred_lr, y_test - y_test_pred_lr, 'Linear Regression', 'blue'),
        (y_test_pred_lasso, y_test - y_test_pred_lasso, 'Lasso Regression', 'purple'),
        (y_test_pred_ridge, y_test - y_test_pred_ridge, 'Ridge Regression', 'orange'),
        (y_test_pred_dt, y_test - y_test_pred_dt, 'Decision Tree', 'green')
    ]

    for idx, (y_pred, residuals, name, color) in enumerate(residual_data):
        axes[idx].scatter(y_pred, residuals, alpha=0.6, color=color, edgecolors='black')
        axes[idx].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[idx].set_xlabel('Predicted Price', fontsize=12)
        axes[idx].set_ylabel('Residuals', fontsize=12)
        axes[idx].set_title(f'{name} - Residual Plot', fontsize=14, fontweight='bold')
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/residual_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved as 'residual_plots.png'\n")

    # Visualization 3: Feature Importance (All Models)
    print("Creating Visualization 3: Feature Importance Comparison (All Models)")
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    axes = axes.ravel()

    # Linear Regression
    top_features_lr = feature_importance_lr.head(10)
    axes[0].barh(top_features_lr['Feature'], abs(top_features_lr['Coefficient']),
                color='skyblue', edgecolor='black')
    axes[0].set_xlabel('Absolute Coefficient Value', fontsize=12)
    axes[0].set_title('Linear Regression - Top 10 Features', fontsize=14, fontweight='bold')
    axes[0].invert_yaxis()

    # Lasso Regression
    top_features_lasso = feature_importance_lasso.head(10)
    axes[1].barh(top_features_lasso['Feature'], abs(top_features_lasso['Coefficient']),
                color='mediumpurple', edgecolor='black')
    axes[1].set_xlabel('Absolute Coefficient Value', fontsize=12)
    axes[1].set_title('Lasso Regression - Top 10 Features', fontsize=14, fontweight='bold')
    axes[1].invert_yaxis()

    # Ridge Regression
    top_features_ridge = feature_importance_ridge.head(10)
    axes[2].barh(top_features_ridge['Feature'], abs(top_features_ridge['Coefficient']),
                color='orange', edgecolor='black')
    axes[2].set_xlabel('Absolute Coefficient Value', fontsize=12)
    axes[2].set_title('Ridge Regression - Top 10 Features', fontsize=14, fontweight='bold')
    axes[2].invert_yaxis()

    # Decision Tree
    top_features_dt = feature_importance_dt.head(10)
    axes[3].barh(top_features_dt['Feature'], top_features_dt['Importance'],
                color='lightgreen', edgecolor='black')
    axes[3].set_xlabel('Importance Score', fontsize=12)
    axes[3].set_title('Decision Tree - Top 10 Features', fontsize=14, fontweight='bold')
    axes[3].invert_yaxis()

    plt.tight_layout()
    plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved as 'feature_importance.png'\n")

    # Visualization 4: Model Performance Comparison
    print("Creating Visualization 4: Model Performance Comparison")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    models = ['Linear\nRegression', 'Lasso\nRegression', 'Ridge\nRegression', 'Decision\nTree']
    train_r2 = [lr_train_r2, lasso_train_r2, ridge_train_r2, dt_train_r2]
    test_r2 = [lr_test_r2, lasso_test_r2, ridge_test_r2, dt_test_r2]

    x = np.arange(len(models))
    width = 0.35

    axes[0].bar(x - width/2, train_r2, width, label='Train', color='lightblue', edgecolor='black')
    axes[0].bar(x + width/2, test_r2, width, label='Test', color='coral', edgecolor='black')
    axes[0].set_xlabel('Model', fontsize=12)
    axes[0].set_ylabel('R^2 Score', fontsize=12)
    axes[0].set_title('R^2 Score Comparison', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    train_rmse = [lr_train_rmse, lasso_train_rmse, ridge_train_rmse, dt_train_rmse]
    test_rmse = [lr_test_rmse, lasso_test_rmse, ridge_test_rmse, dt_test_rmse]

    axes[1].bar(x - width/2, train_rmse, width, label='Train', color='lightblue', edgecolor='black')
    axes[1].bar(x + width/2, test_rmse, width, label='Test', color='coral', edgecolor='black')
    axes[1].set_xlabel('Model', fontsize=12)
    axes[1].set_ylabel('RMSE', fontsize=12)
    axes[1].set_title('RMSE Comparison (Lower is Better)', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Saved as 'model_comparison.png'\n")

    print("MACHINE LEARNING IMPLEMENTATION COMPLETED")

    # Return models and results
    results = {
        'linear_regression': {
            'model': lr_model,
            'train_r2': lr_train_r2,
            'test_r2': lr_test_r2,
            'train_rmse': lr_train_rmse,
            'test_rmse': lr_test_rmse,
            'train_mae': lr_train_mae,
            'test_mae': lr_test_mae,
            'feature_importance': feature_importance_lr
        },
        'lasso_regression': {
            'model': lasso_model,
            'train_r2': lasso_train_r2,
            'test_r2': lasso_test_r2,
            'train_rmse': lasso_train_rmse,
            'test_rmse': lasso_test_rmse,
            'train_mae': lasso_train_mae,
            'test_mae': lasso_test_mae,
            'feature_importance': feature_importance_lasso
        },
        'ridge_regression': {
            'model': ridge_model,
            'train_r2': ridge_train_r2,
            'test_r2': ridge_test_r2,
            'train_rmse': ridge_train_rmse,
            'test_rmse': ridge_test_rmse,
            'train_mae': ridge_train_mae,
            'test_mae': ridge_test_mae,
            'feature_importance': feature_importance_ridge
        },
        'decision_tree': {
            'model': dt_model,
            'train_r2': dt_train_r2,
            'test_r2': dt_test_r2,
            'train_rmse': dt_train_rmse,
            'test_rmse': dt_test_rmse,
            'train_mae': dt_train_mae,
            'test_mae': dt_test_mae,
            'feature_importance': feature_importance_dt
        },
        'best_model': best_model_name,
        'X_test': X_test,
        'y_test': y_test
    }

    return results
