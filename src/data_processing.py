from pandas import DataFrame
import pandas as pd
import numpy as np


def data_cleaning_and_processing(housing_dataframe: DataFrame) -> DataFrame:
    """
    Clean and preprocess the housing dataset

    :param housing_dataframe: Raw housing dataframe
    :return: Cleaned and processed housing dataframe
    """
    df_copy = housing_dataframe.copy()

    print("Missing values:")
    print(df_copy.isna().any().any())

    # Convert yes/no values to booleans
    print("Data types of columns before:")
    print(df_copy.dtypes)

    # Define the mapping dictionary
    mapping_dict = {'yes': True, 'no': False}
    boolean_columns = ["mainroad", "guestroom", "basement", "hotwaterheating",
                      "airconditioning", "prefarea"]

    # the mapping to the boolean columns
    for column in boolean_columns:
        df_copy[column] = df_copy[column].map(mapping_dict)

    # furnishing mapping
    furnishing_dict = {'unfurnished': 0, 'semi-furnished': 1, 'furnished': 2}
    df_copy["furnishinglevel"] = df_copy["furnishingstatus"].map(furnishing_dict)

    print("Data types of columns after:")
    print(df_copy.dtypes)

    return df_copy


def feature_engineering(housing_dataframe: DataFrame) -> DataFrame:
    """
    Create derived features from existing data

    :param housing_dataframe: Cleaned housing dataframe
    :return: Dataframe with engineered features
    """
    df_copy = housing_dataframe.copy()


    df_copy['total_rooms'] = df_copy['bedrooms'] + df_copy['bathrooms']


    df_copy['bath_bed_ratio'] = df_copy['bathrooms'] / df_copy['bedrooms']


    df_copy['has_parking'] = (df_copy['parking'] > 0).astype(int)

    df_copy['luxury_score'] = (
        df_copy['mainroad'].astype(int) +
        df_copy['guestroom'].astype(int) +
        df_copy['basement'].astype(int) +
        df_copy['hotwaterheating'].astype(int) +
        df_copy['airconditioning'].astype(int) +
        df_copy['has_parking'].astype(int) +
        df_copy['furnishinglevel'].astype(int) +
        df_copy['prefarea'].astype(int) * 2
    )

    # House size categories based on area
    df_copy['house_size_category'] = pd.cut(
        df_copy['area'],
        bins=[0, 5000, 8000, 12000],
        labels=['Small', 'Medium', 'Large']
    )

    print(f"Original features: {len(housing_dataframe.columns)}")
    print(f"New feature names: {list(df_copy.columns[len(housing_dataframe.columns):])}")

    return df_copy


def detect_and_remove_outliers(housing_dataframe: DataFrame, iqr_multiplier=1) -> DataFrame:
    """
    Detect and remove outliers using IQR (Interquartile Range) method

    :param housing_dataframe: Dataframe to process
    :param iqr_multiplier: Multiplier for IQR (default: 1.5)
    :return: Dataframe with outliers removed
    """
    df_copy = housing_dataframe.copy()

    # Select only numeric columns (exclude categorical and boolean)
    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()

    # Exclude discrete columns from outlier detection
    exclude_cols = ['bedrooms', 'bathrooms', 'stories', 'parking', 'has_parking',
                    'furnishinglevel', 'luxury_score', 'total_rooms']
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

    original_count = len(df_copy)
    rows_to_remove = set()

    for col in numeric_cols:
        Q1 = df_copy[col].quantile(0.25)
        Q3 = df_copy[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - iqr_multiplier * IQR
        upper_bound = Q3 + iqr_multiplier * IQR

        outliers_mask = (df_copy[col] < lower_bound) | (df_copy[col] > upper_bound)

        rows_to_remove.update(df_copy[outliers_mask].index.tolist())

    # Remove rows with outliers
    if rows_to_remove:
        df_copy = df_copy.drop(index=list(rows_to_remove))
        df_copy = df_copy.reset_index(drop=True)
        print(f"Dataset size: {original_count} -> {len(df_copy)} rows")
    else:
        print("No outliers detected in any column")

    return df_copy
