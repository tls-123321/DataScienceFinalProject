from pandas import DataFrame
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def data_analysis(housing_data: DataFrame, output_dir: str = 'reports/figures') -> DataFrame:
    """
    Perform comprehensive exploratory data analysis

    :param housing_data: Housing dataframe with engineered features
    :param output_dir: Directory to save visualizations
    :return: Housing data (unchanged)
    """
    # Overall statistics
    print("Basic Statistics for Numerical Features:")
    print(housing_data.describe())

    # Additional statistics
    print("Statistics on numerical columns:")
    numeric_cols = housing_data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        print(f"\n{col}:")
        print(f"Mean: {housing_data[col].mean():.2f}")
        print(f"Median: {housing_data[col].median():.2f}")
        print(f"Std Dev: {housing_data[col].std():.2f}")

    # Correlation matrix
    correlation_matrix = housing_data.select_dtypes(include=[np.number]).corr()

    # Correlations with price (print to console)
    price_corr = correlation_matrix['price'].sort_values(ascending=False)
    print(price_corr)

    # Visualization 1: CORRELATION HEATMAP
    plt.figure(figsize=(14, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1)
    plt.title('Correlation Heatmap - All Numerical Features', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 2: DISTRIBUTION PLOTS (Histograms + KDE)
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    axes = axes.ravel()

    key_features = ['price', 'area', 'bedrooms', 'bathrooms', 'stories',
                    'parking', 'total_rooms', 'luxury_score', 'bath_bed_ratio']

    # Define which features are discrete (integer-valued)
    discrete_features = ['bedrooms', 'bathrooms', 'stories', 'parking', 'total_rooms', 'luxury_score']

    for idx, col in enumerate(key_features):
        if col in discrete_features:
            # For discrete features, use integer bins
            unique_vals = sorted(housing_data[col].unique())
            bins = np.arange(min(unique_vals) - 0.5, max(unique_vals) + 1.5, 1)
            sns.histplot(housing_data[col], bins=bins, kde=False, ax=axes[idx],
                        color='steelblue', edgecolor='black', discrete=True)
            # Set x-axis ticks to show only integer values
            axes[idx].set_xticks(unique_vals)
        else:
            # For continuous features, use default bins with KDE
            sns.histplot(housing_data[col], kde=True, ax=axes[idx], color='steelblue')

        axes[idx].set_title(f'Distribution of {col}', fontweight='bold')
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel('Count')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/distribution_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 3: BOX PLOTS (for outlier detection)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()

    box_features = ['price', 'area', 'total_rooms', 'luxury_score',
                    'bath_bed_ratio', 'parking']

    for idx, col in enumerate(box_features):
        sns.boxplot(y=housing_data[col], ax=axes[idx], color='lightcoral')
        axes[idx].set_title(f'Box Plot: {col}', fontweight='bold')
        axes[idx].set_ylabel(col)

        # Calculate and display outliers
        Q1 = housing_data[col].quantile(0.25)
        Q3 = housing_data[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers = housing_data[(housing_data[col] < Q1 - 1.1 * IQR) |
                                (housing_data[col] > Q3 + 1.1 * IQR)][col]
        axes[idx].text(0.02, 0.98, f'Outliers: {len(outliers)}',
                      transform=axes[idx].transAxes, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/boxplots_outliers.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 4: SCATTER PLOTS with trend lines
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    scatter_pairs = [
        ('area', 'price'),
        ('total_rooms', 'price'),
        ('luxury_score', 'price'),
        ('bath_bed_ratio', 'price')
    ]

    for idx, (x_col, y_col) in enumerate(scatter_pairs):
        ax = axes[idx // 2, idx % 2]
        sns.regplot(x=housing_data[x_col], y=housing_data[y_col],
                   ax=ax, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
        ax.set_title(f'{x_col} vs {y_col}', fontweight='bold')
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)

        # Calculate R-squared
        corr = housing_data[[x_col, y_col]].corr().iloc[0, 1]
        ax.text(0.05, 0.95, f'R^2 = {corr**2:.3f}', transform=ax.transAxes,
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/scatter_plots_trends.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 5: PAIR PLOT (multivariate analysis)
    key_vars = ['price', 'area', 'total_rooms', 'luxury_score', 'bath_bed_ratio']
    pairplot_data = housing_data[key_vars]

    sns.pairplot(pairplot_data, diag_kind='kde', plot_kws={'alpha':0.6})
    plt.suptitle('Pair Plot - Key Features', y=1.02, fontsize=16, fontweight='bold')
    plt.savefig(f'{output_dir}/pairplot.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 6: VIOLIN PLOTS
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sns.violinplot(x='house_size_category', y='price', data=housing_data,
                  ax=axes[0], palette='Set2')
    axes[0].set_title('Price Distribution by House Size', fontweight='bold')
    axes[0].tick_params(axis='x', rotation=45)

    sns.violinplot(x='house_size_category', y='luxury_score', data=housing_data,
                  ax=axes[1], palette='Set3')
    axes[1].set_title('Luxury Score by House Size', fontweight='bold')
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/violin_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Visualization 7: PIE CHART
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # House size distribution
    size_counts = housing_data['house_size_category'].value_counts()
    axes[0].pie(size_counts, labels=size_counts.index, autopct='%1.1f%%',
               startangle=90, colors=sns.color_palette('pastel'))
    axes[0].set_title('Distribution of House Sizes', fontweight='bold')

    # Parking distribution
    parking_counts = housing_data['has_parking'].value_counts()
    parking_labels = ['Has Parking', 'No Parking']
    axes[1].pie(parking_counts, labels=parking_labels, autopct='%1.1f%%',
               startangle=90, colors=['#90EE90', '#FFB6C1'])
    axes[1].set_title('Parking Availability', fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/pie_charts.png', dpi=300, bbox_inches='tight')
    plt.show()

    # KEY INSIGHTS
    print("Top 5 Features Correlated with Price:")
    for i, (feature, corr) in enumerate(price_corr[1:6].items(), 1):
        print(f"  {i}. {feature}: {corr:.3f}")

    print(f"\nMost common house size: {housing_data['house_size_category'].mode()[0]}")
    print(f"Average luxury score: {housing_data['luxury_score'].mean():.2f}")
    print(f"Percentage with parking: {housing_data['has_parking'].mean()*100:.1f}%")

    return housing_data
