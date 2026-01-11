# Data Documentation
---

## Table of Contents
1. [Data Dictionary](#data-dictionary)
2. [Data Acquisition](#data-acquisition)
3. [Data Preprocessing Pipeline](#data-preprocessing-pipeline)
4. [Feature Engineering](#feature-engineering)

---

## Data Dictionary

### Original Features

| Feature Name | Data Type | Description | Values/Range | Example |
|--------------|-----------|-------------|--------------|---------|
| `price` | Integer | Sale price of the house (target variable) | 1,750,000 - 13,300,000 | 4,200,000 |
| `area` | Integer | Lot area in square feet | 1650 - 16200 | 7420 |
| `bedrooms` | Integer | Number of bedrooms | 1 - 6 | 3 |
| `bathrooms` | Integer | Number of bathrooms | 1 - 4 | 2 |
| `stories` | Integer | Number of stories/floors | 1 - 4 | 2 |
| `parking` | Integer | Number of parking spaces | 0 - 3 | 2 |
| `mainroad` | Boolean | Whether property is adjacent to main road | True/False (originally yes/no) | True |
| `guestroom` | Boolean | Whether house has a guest room | True/False (yes/no) | False |
| `basement` | Boolean | Whether house has a basement | True/False (yes/no) | True |
| `hotwaterheating` | Boolean | Whether house has hot water heating | True/False (yes/no) | False |
| `airconditioning` | Boolean | Whether house has air conditioning | True/False (yes/no) | True |
| `prefarea` | Boolean | Whether house is in preferred neighborhood area | True/False (yes/no) | True |
| `furnishingstatus` | Categorical | Original furnishing status | unfurnished, semi-furnished, furnished | semi-furnished |

### Engineered Features

| Feature Name | Data Type | Description | Calculation/Logic | Range | Example |
|--------------|-----------|-------------|-------------------|---------|-------|
| `furnishinglevel` | Integer | Numeric encoding of furnishing status | 0=unfurnished, 1=semi-furnished, 2=furnished | 1 |
| `total_rooms` | Integer | Total count of bedrooms and bathrooms | bedrooms + bathrooms | 5 |
| `bath_bed_ratio` | Float | Ratio of bathrooms to bedrooms | bathrooms / bedrooms | 0.67 |
| `has_parking` | Integer | Binary indicator for parking availability | 0 (no parking), 1 (has parking) | 1 |
| `luxury_score` | Integer | Composite amenity score | 0 - 10 | 7 |
| `house_size_category` | Category | Size classification based on area | Small, Medium, Large | Medium |

### Original Boolean Features (Converted from yes/no)

| Feature Name | Data Type | Description | Values | Example |
|--------------|-----------|-------------|--------|---------|
| `mainroad` | Boolean | Whether property is located on main road | True/False | True |
| `guestroom` | Boolean | Whether property has a guest room | True/False | False |
| `basement` | Boolean | Whether property has a basement | True/False | True |
| `hotwaterheating` | Boolean | Whether house has hot water heating | True/False | False |
| `airconditioning` | Boolean | Whether house has air conditioning | True/False | True |
| `prefarea` | Boolean | Whether property is in preferred area | True/False | True |

### Original Numerical Features

| Feature Name | Data Type | Description | Values/Range | Example |
|--------------|-----------|-------------|--------------|---------|
| `area` | Integer | Lot area in square feet | 1650 - 16200 | 7420 |
| `bedrooms` | Integer | Number of bedrooms | 1 - 6 | 3 |
| `bathrooms` | Integer | Number of bathrooms | 1 - 4 | 2 |
| `stories` | Integer | Number of stories/floors | 1 - 4 | 2 |
| `parking` | Integer | Number of parking spaces | 0 - 3 | 2 |

### Original Categorical Features

| Feature Name | Data Type | Description | Original Values | Processed Values |
|--------------|-----------|-------------|-----------------|------------------|
| `mainroad` | Boolean | Property located on main road | yes/no | True/False |
| `guestroom` | Boolean | Has guest room | yes/no | True/False |
| `basement` | Boolean | Has basement | yes/no | True/False |
| `hotwaterheating` | Boolean | Has hot water heating | yes/no | True/False |
| `airconditioning` | Boolean | Has air conditioning | yes/no | True/False |
| `prefarea` | Boolean | Located in preferred area | yes/no | True/False |
| `furnishingstatus` | String | Furnishing status of the house | unfurnished, semi-furnished, furnished | semi-furnished |
| `furnishinglevel` | Integer | Numeric encoding of furnishing status | 0 (unfurnished), 1 (semi-furnished), 2 (furnished) | 1 |

### Feature Details

#### Numerical Features
- **price**: Target variable representing the sale price of the house in currency units
- **area**: Total lot area in square feet
- **bedrooms**: Number of bedrooms (1-6)
- **bathrooms**: Number of bathrooms (1-4)
- **stories**: Number of floors/stories (1-4)
- **parking**: Number of parking spaces available (0-3)

#### Boolean Features (Original)
All binary features were originally encoded as "yes"/"no" and converted to boolean (True/False):

- `mainroad`: Whether the property is located on a main road
- `guestroom`: Whether the property has a guest room
- `basement`: Whether the property has a basement
- `hotwaterheating`: Whether the property has hot water heating
- `airconditioning`: Whether the property has air conditioning
- `prefarea`: Whether the property is in a preferred area

#### Categorical Features

| Feature Name | Data Type | Description | Values | Encoded As |
|--------------|-----------|-------------|--------|------------|
| `furnishingstatus` | String | Original furnishing status | unfurnished, semi-furnished, furnished | Categorical |
| `furnishinglevel` | Integer | Numeric encoding of furnishing status | 0 (unfurnished), 1 (semi-furnished), 2 (furnished) | 1 |

---

### Luxury Score Calculation
The `luxury_score` is computed as follows:
```
luxury_score = mainroad + guestroom + basement + hotwaterheating + 
               airconditioning + has_parking + furnishinglevel + (prefarea × 2)
```
- Range: 0-10
- Higher score indicates more luxurious property

### House Size Categories
Based on area (square feet):
- **Small**: 0 - 5,000 sq ft
- **Medium**: 5,001 - 8,000 sq ft
- **Large**: 8,001 - 12,000 sq ft


---

## Data Acquisition

### Source Information
- **Dataset Name**: Housing Price Dataset
- **Format**: CSV (Comma-Separated Values)
- **File Name**: `Housing.csv`
- **Original Size**: 545 rows × 13 columns
- **License**: Public dataset for educational purposes

### Download Instructions

#### Option 1: Direct Download
If the dataset is hosted on a public repository (e.g., Kaggle, UCI ML Repository):

1. Visit the data source URL
2. Click the "Download" button
3. Extract the downloaded file if compressed
4. Place `Housing.csv` in the `data/raw/` directory of this project

#### Option 2: Clone Repository
If the dataset is included in the project repository:


### Dataset Structure
After acquisition, your directory should look like:
```
housing-price-prediction/
├── data/
│   ├── raw/
│   │   └── Housing.csv          # Original dataset (place here)
│   └── processed/
│       ├── housing_cleaned.csv
│       ├── housing_no_outliers.csv
│       └── housing_engineered.csv
```

---

## Data Preprocessing Pipeline

The data preprocessing pipeline consists of three main stages, executed in sequence:

### Stage 1: Data Cleaning and Processing
**Function**: `data_cleaning_and_processing()`  
**Input**: Raw `Housing.csv`  
**Output**: `housing_cleaned.csv`

#### Operations Performed:
1. **Missing Value Check**
   - Verified no missing values exist in the dataset
   - All columns contain complete data

2. **Boolean Conversion**
   - Converted 'yes'/'no' string values to boolean (True/False)
   - **Affected columns**: 
     - `mainroad`
     - `guestroom`
     - `basement`
     - `hotwaterheating`
     - `airconditioning`
     - `prefarea`

3. **Furnishing Level Encoding**
   - Mapped categorical furnishing status to ordinal numeric values
   - **Mapping**:
     - `unfurnished` → 0
     - `semi-furnished` → 1
     - `furnished` → 2
   - **New column**: `furnishinglevel`

**Result**: Clean dataset with consistent data types ready for analysis

---

### Stage 2: Outlier Detection and Removal
**Function**: `detect_and_remove_outliers()`  
**Input**: `housing_cleaned.csv`  
**Output**: `housing_no_outliers.csv`

#### Method: IQR (Interquartile Range)
- **Formula**: 
  - Lower Bound = Q1 - (1.1 × IQR)
  - Upper Bound = Q3 + (1.1 × IQR)
  - IQR = Q3 - Q1

- **IQR Multiplier**: 1.1 (slightly more conservative than standard 1.5)

#### Columns Analyzed for Outliers:
- `price` (target variable)
- `area`
- `bath_bed_ratio` (derived feature)

#### Columns Excluded from Outlier Detection:
Discrete/categorical features that shouldn't be treated as outliers:
- `bedrooms`
- `bathrooms`
- `stories`
- `parking`
- `has_parking`
- `furnishinglevel`
- `luxury_score`
- `total_rooms`

#### Impact:
- **Original size**: 545 rows
- **After removal**: ~490-520 rows (exact number depends on outlier threshold)
- Removes extreme values that could skew model training

---

### Stage 3: Feature Engineering
**Function**: `feature_engineering()`  
**Input**: `housing_no_outliers.csv`  
**Output**: `housing_engineered.csv`

#### New Features Created:

1. **`total_rooms`**
   - **Formula**: `bedrooms + bathrooms`
   - **Purpose**: Captures overall house capacity
   - **Type**: Integer

2. **`bath_bed_ratio`**
   - **Formula**: `bathrooms / bedrooms`
   - **Purpose**: Indicates luxury/comfort level (higher ratio = more bathrooms per bedroom)
   - **Type**: Float

3. **`has_parking`**
   - **Formula**: `1 if parking > 0 else 0`
   - **Purpose**: Binary indicator for parking availability
   - **Type**: Integer (0 or 1)

4. **`luxury_score`**
   - **Formula**: Sum of amenities (see formula above)
   - **Purpose**: Composite metric for property quality
   - **Type**: Integer (0-10 scale)
   - **Components**:
     - All boolean amenities (mainroad, guestroom, basement, etc.)
     - Parking availability
     - Furnishing level
     - Preferred area (weighted 2×)

5. **`house_size_category`**
   - **Formula**: Binning based on area
   - **Purpose**: Categorical size classification
   - **Type**: Categorical (Small/Medium/Large)

**Result**: Enhanced dataset with 18 total features (13 original + 5 engineered)

---

## Data Quality Notes

### Validation Checks Performed:
- ✅ No missing values detected
- ✅ No duplicate rows found
- ✅ All numeric ranges are valid (no negative prices, areas, etc.)
- ✅ Boolean columns properly encoded
- ✅ Outliers identified and removed using statistical methods

### Known Limitations:
- Dataset size is relatively small (545 rows) - may limit model generalization
- Geographic location not specified - prices may vary by region
- Time period not specified - prices may not reflect current market
- No information on property age or condition

### Recommendations for Usage:
1. Use this dataset for educational/experimental purposes
2. For production models, consider:
   - Larger dataset with more samples
   - Additional features (location, property age, condition)
   - Recent market data
   - Cross-validation with external datasets

---

## File Outputs

After running the complete pipeline (`main.py`), the following files are generated:

### Processed Data:
- `data/processed/housing_cleaned.csv` - After Stage 1
- `data/processed/housing_no_outliers.csv` - After Stage 2
- `data/processed/housing_engineered.csv` - After Stage 3 (final dataset)

### Visualizations:
Located in `reports/figures/`:
- `correlation_heatmap.png`
- `distribution_plots.png`
- `boxplots_outliers.png`
- `scatter_plots_trends.png`
- `pairplot.png`
- `violin_plots.png`
- `pie_charts.png`
- `actual_vs_predicted.png`
- `residual_plots.png`
- `feature_importance.png`
- `model_comparison.png`

### Model Results:
Located in `reports/results/`:
- `model_performance.csv` - Metrics summary
- `model_performance_report.txt` - Detailed report

---