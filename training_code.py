# # AC420 Final Project: Financial Health Predictor
# 
# **Boston University - Questrom School of Business**
# 
# **Course:** AC420 Introduction to Financial Analytics
# 
# **Professor:** Peter Wysocki
# 
# **Team Members:** GiBeom Kim and Myungjun Park
# 
# ---
# 
# ## Project Objective
# 
# The objective of this project is to develop a machine learning model that predicts the probability of a company reporting negative net income in the following fiscal year using historical financial ratios.
# 
# ## Data Sources
# 
# - WRDS Compustat North America: Historical annual financial statements from 2004 to 2025.
# - Yahoo Finance: Latest available financial statements for company-level predictions.
# 
# ## Methodology
# 
# We will calculate financial ratios that measure corporate leverage, profitability, operational efficiency, revenue growth, debt-servicing capacity, and cash flow generation.
# 
# Two logistic regression specifications will be trained and compared to determine which combination of financial ratios provides stronger predictive performance.
# 
# ## Dependent Variable
# 
# - 1: Negative net income in the following fiscal year.
# - 0: Non-negative net income in the following fiscal year.

# ## 1. Import Python Libraries

# Import data analysis libraries
import pandas as pd
import numpy as np

# Import data visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Import machine learning libraries
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Import model evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    average_precision_score,
    brier_score_loss
)

# Import statistical analysis tools
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Import model export libraries
import joblib
import json

print("All libraries imported successfully.")


# ## 2. Import Historical Compustat Data

from google.colab import files

uploaded = files.upload()


# Read the Compustat CSV file
df = pd.read_csv(
    "compustat_2004_2025.csv",
    dtype={"gvkey": str},
    low_memory=False
)

# Standardize column names
df.columns = df.columns.str.strip().str.lower()

# Display dataset dimensions
print("Number of observations:", df.shape[0])
print("Number of variables:", df.shape[1])

# Display available variables
print("\nColumn names:")
print(df.columns.tolist())


# ## 3. Exploratory Data Analysis

# Display dataset information
df.info()

# Examine missing values
missing_values = pd.DataFrame({
    "Missing Count": df.isna().sum(),
    "Missing Percentage": df.isna().mean() * 100
})

missing_values = missing_values.sort_values(
    "Missing Percentage",
    ascending=False
)

print("\nMissing Values:")
display(missing_values.round(2))

# Examine the number of unique companies
print("\nUnique Companies:", df["gvkey"].nunique())

# Examine fiscal year coverage
print("Earliest Fiscal Year:", df["fyear"].min())
print("Latest Fiscal Year:", df["fyear"].max())

# Identify duplicate company-year observations
print(
    "Duplicate Company-Year Observations:",
    df.duplicated(subset=["gvkey", "fyear"]).sum()
)


# ## 4. Data Cleaning

# Create a copy of the original dataset
df_clean = df.copy()

# Record the original sample size
original_rows = len(df_clean)

print("Original observations:", original_rows)
print("Original unique companies:", df_clean["gvkey"].nunique())


# Verify WRDS screening variables
screening_variables = [
    "consol", "indfmt", "datafmt", "curcd", "costat"
]

for col in screening_variables:
    print(f"\n{col}:")
    print(df_clean[col].value_counts())


# ### 4.1. Handle Duplicate Company-Year Observations

# Identify duplicate company-year observations
duplicate_mask = df_clean.duplicated(
    subset=["gvkey", "fyear"],
    keep=False
)

duplicate_rows = df_clean[duplicate_mask]

print("Rows involved in duplicate groups:", len(duplicate_rows))

# Count duplicate company-year groups
print(
    "Duplicate company-year groups:",
    duplicate_rows.groupby(["gvkey", "fyear"]).ngroups
)

# Remove completely identical observations
before = len(df_clean)

df_clean = df_clean.drop_duplicates()

print("Identical rows removed:", before - len(df_clean))

# Identify remaining conflicting company-year observations
conflicting_mask = df_clean.duplicated(
    subset=["gvkey", "fyear"],
    keep=False
)

print("Remaining conflicting rows:", conflicting_mask.sum())

# Remove ambiguous company-year records
df_clean = df_clean.loc[~conflicting_mask].copy()

print("Remaining observations:", len(df_clean))

print(
    "Remaining company-year duplicates:",
    df_clean.duplicated(["gvkey", "fyear"]).sum()
)


# ### 4.2. Preserve Historical Net Income and Sales

# Preserve historical values for fiscal-year matching
historical_outcomes = df_clean[
    ["gvkey", "fyear", "ni", "sale", "fyr"]
].copy()

print("Historical outcome records:", len(historical_outcomes))


# ### 4.3. Restrict Sample to U.S. Companies

# Examine countries of incorporation
print("Top 10 Countries of Incorporation:")
print(df_clean["fic"].value_counts().head(10))

# Record sample size before filtering
before = len(df_clean)

# Retain U.S.-incorporated companies
df_clean = df_clean[df_clean["fic"] == "USA"].copy()

print("\nObservations removed:", before - len(df_clean))
print("Remaining observations:", len(df_clean))
print("Remaining unique companies:", df_clean["gvkey"].nunique())


# ### 4.4. Exclude Financial Institutions

# Convert SIC variables to numeric
df_clean["sich"] = pd.to_numeric(
    df_clean["sich"], errors="coerce"
)

df_clean["sic"] = pd.to_numeric(
    df_clean["sic"], errors="coerce"
)

# Use historical SIC where available
# Use current SIC as a fallback
df_clean["sic_final"] = df_clean["sich"].fillna(
    df_clean["sic"]
)

# Identify financial institutions
financial_mask = df_clean["sic_final"].between(
    6000, 6999
)

before = len(df_clean)

print("Financial sector observations:", financial_mask.sum())
print("Missing SIC observations:", df_clean["sic_final"].isna().sum())

# Exclude financial institutions and unknown industries
df_clean = df_clean[
    ~financial_mask & df_clean["sic_final"].notna()
].copy()

print("Observations removed:", before - len(df_clean))
print("Remaining observations:", len(df_clean))
print("Remaining unique companies:", df_clean["gvkey"].nunique())


# ### 4.5. Remove Invalid Total Assets

# Examine invalid total assets
print("Missing total assets:", df_clean["at"].isna().sum())
print("Zero total assets:", (df_clean["at"] == 0).sum())
print("Negative total assets:", (df_clean["at"] < 0).sum())

before = len(df_clean)

# Retain observations with positive total assets
df_clean = df_clean[df_clean["at"] > 0].copy()

print("\nObservations removed:", before - len(df_clean))
print("Remaining observations:", len(df_clean))
print("Remaining unique companies:", df_clean["gvkey"].nunique())


# ### 4.6. Remaining Missing Financial Data

# Core financial variables
financial_columns = [
    "at",
    "dlc",
    "dltt",
    "ni",
    "sale",
    "ebit",
    "xint",
    "oancf"
]

# Calculate remaining missing values
missing_after = pd.DataFrame({
    "Missing Count": df_clean[financial_columns].isna().sum(),
    "Missing Percentage":
        df_clean[financial_columns].isna().mean() * 100
})

missing_after = missing_after.sort_values(
    "Missing Percentage",
    ascending=False
)

display(missing_after.round(2))


# Investigate interest expense observations
print("Missing interest expense:",
      df_clean["xint"].isna().sum())

print("Zero interest expense:",
      (df_clean["xint"] == 0).sum())

print("Negative interest expense:",
      (df_clean["xint"] < 0).sum())

print("Positive interest expense:",
      (df_clean["xint"] > 0).sum())

# Calculate total interest-bearing debt
total_debt = df_clean["dlc"] + df_clean["dltt"]

# Investigate missing interest expense by debt status
print("\nMissing interest expense with zero debt:",
      (df_clean["xint"].isna() & (total_debt == 0)).sum())

print("Missing interest expense with positive debt:",
      (df_clean["xint"].isna() & (total_debt > 0)).sum())

print("Missing interest expense with unknown debt:",
      (df_clean["xint"].isna() & total_debt.isna()).sum())

print("Zero interest expense with negative EBIT:",
      ((df_clean["xint"] == 0) & (df_clean["ebit"] < 0)).sum())


# Examine sales data
print("Missing sales:",
      df_clean["sale"].isna().sum())

print("Zero sales:",
      (df_clean["sale"] == 0).sum())

print("Negative sales:",
      (df_clean["sale"] < 0).sum())

# Examine net income data
print("\nMissing net income:",
      df_clean["ni"].isna().sum())

print("Negative net income:",
      (df_clean["ni"] < 0).sum())

print("Non-negative net income:",
      (df_clean["ni"] >= 0).sum())

# Examine debt data
print("\nMissing short-term debt:",
      df_clean["dlc"].isna().sum())

print("Missing long-term debt:",
      df_clean["dltt"].isna().sum())

print("Negative total debt:",
      ((df_clean["dlc"] + df_clean["dltt"]) < 0).sum())


# Summarize the initial data cleaning process
remaining_rows = len(df_clean)

removed_rows = original_rows - remaining_rows

retention_rate = remaining_rows / original_rows * 100

cleaning_summary = pd.DataFrame({
    "Metric": [
        "Original Observations",
        "Remaining Observations",
        "Removed Observations",
        "Original Unique Companies",
        "Remaining Unique Companies",
        "Sample Retention Rate (%)"
    ],
    "Value": [
        original_rows,
        remaining_rows,
        removed_rows,
        df["gvkey"].nunique(),
        df_clean["gvkey"].nunique(),
        round(retention_rate, 2)
    ]
})

display(cleaning_summary)

# Verify uniqueness
print(
    "\nDuplicate Company-Year Records:",
    df_clean.duplicated(["gvkey", "fyear"]).sum()
)

# Verify historical coverage
print("Earliest Fiscal Year:", df_clean["fyear"].min())
print("Latest Fiscal Year:", df_clean["fyear"].max())


# ## 5. Feature Engineering
# 
# This section calculates seven candidate financial ratios
# used in the two logistic regression specifications.
# 
# Financial ratios measure corporate leverage, profitability,
# operational efficiency, revenue growth, interest coverage,
# and operating cash flow generation.

# Create a separate DataFrame for feature engineering
df_model = df_clean.copy()

# Sort observations by company and fiscal year
df_model = df_model.sort_values(
    ["gvkey", "fyear"]
).reset_index(drop=True)

print("Starting observations:", len(df_model))
print("Unique companies:", df_model["gvkey"].nunique())


# ### 5.1. Debt-to-Assets

# Calculate total interest-bearing debt
df_model["total_debt"] = (
    df_model["dlc"] + df_model["dltt"]
)

# Calculate Debt-to-Assets
df_model["debt_to_assets"] = np.where(
    (df_model["dlc"] >= 0) &
    (df_model["dltt"] >= 0),
    df_model["total_debt"] / df_model["at"],
    np.nan
)

print("Debt-to-Assets calculated.")
print("Valid observations:",
      df_model["debt_to_assets"].notna().sum())


# ### 5.2. Return on Assets (ROA)

# Calculate Return on Assets
df_model["roa"] = (
    df_model["ni"] / df_model["at"]
)

print("ROA calculated.")
print("Valid observations:",
      df_model["roa"].notna().sum())


# ### 5.3. Net Profit Margin

# Calculate Net Profit Margin
df_model["profit_margin"] = (
    df_model["ni"] /
    df_model["sale"].where(df_model["sale"] > 0)
)

print("Net Profit Margin calculated.")
print("Valid observations:",
      df_model["profit_margin"].notna().sum())


# ### 5.4. Revenue Growth

# Create a DataFrame containing prior-year sales
prior_sales = historical_outcomes[
    ["gvkey", "fyear", "sale", "fyr"]
].copy()

# Shift fiscal year forward to match current-year data
prior_sales["fyear"] = prior_sales["fyear"] + 1

# Rename historical variables
prior_sales = prior_sales.rename(columns={
    "sale": "prior_sale",
    "fyr": "prior_fyr"
})

# Merge current-year data with prior-year sales
df_model = df_model.merge(
    prior_sales,
    on=["gvkey", "fyear"],
    how="left",
    validate="one_to_one"
)

# Calculate Revenue Growth
valid_growth = (
    (df_model["prior_sale"] > 0) &
    (df_model["sale"] >= 0) &
    (df_model["fyr"] == df_model["prior_fyr"])
)

df_model["revenue_growth"] = (
    (df_model["sale"] - df_model["prior_sale"]) /
    df_model["prior_sale"].where(valid_growth)
)

print("Revenue Growth calculated.")
print("Valid observations:",
      df_model["revenue_growth"].notna().sum())


# ### 5.5. Asset Turnover

# Calculate Asset Turnover
df_model["asset_turnover"] = (
    df_model["sale"].where(df_model["sale"] >= 0) /
    df_model["at"]
)

print("Asset Turnover calculated.")
print("Valid observations:",
      df_model["asset_turnover"].notna().sum())


# ### 5.6. Adjusted Interest Coverage
# 
# A minimum interest expense denominator equal to 0.1%
# of total assets is applied to avoid division by zero
# and instability from very small interest expenses.
# 
# Missing and negative interest expense values are treated
# as unavailable rather than assumed to be zero.

# Minimum interest denominator as a fraction of assets
interest_floor = 0.001

# Calculate minimum denominator
minimum_interest = (
    interest_floor * df_model["at"]
)

# Adjust the interest expense denominator
adjusted_interest = np.maximum(
    df_model["xint"],
    minimum_interest
)

# Calculate Adjusted Interest Coverage
df_model["interest_coverage"] = (
    df_model["ebit"] /
    adjusted_interest.where(df_model["xint"] >= 0)
)

print("Adjusted Interest Coverage calculated.")
print("Valid observations:",
      df_model["interest_coverage"].notna().sum())

print("Observations affected by denominator floor:",
      ((df_model["xint"] >= 0) &
       (df_model["xint"] < minimum_interest)).sum())


# ### 5.7. Operating Cash Flow to Assets

# Calculate Operating Cash Flow to Assets
df_model["ocf_to_assets"] = (
    df_model["oancf"] / df_model["at"]
)

print("OCF-to-Assets calculated.")
print("Valid observations:",
      df_model["ocf_to_assets"].notna().sum())


# ### 5.8. Financial Ratio Summary

# Define all candidate financial ratios
all_features = [
    "debt_to_assets",
    "roa",
    "profit_margin",
    "revenue_growth",
    "asset_turnover",
    "interest_coverage",
    "ocf_to_assets"
]

# Replace infinite values with missing values
df_model[all_features] = (
    df_model[all_features].replace(
        [np.inf, -np.inf], np.nan
    )
)

# Summarize financial ratio availability
ratio_summary = pd.DataFrame({
    "Valid Observations":
        df_model[all_features].notna().sum(),

    "Missing Observations":
        df_model[all_features].isna().sum(),

    "Missing Percentage":
        df_model[all_features].isna().mean() * 100
})

display(ratio_summary.round(2))

# Display descriptive statistics
display(
    df_model[all_features].describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.99]
    ).round(4)
)


# ## 6. Dependent Variable Construction
# 
# The dependent variable is a binary indicator of whether
# a company reports negative net income in the following
# fiscal year.
# 
# Target = 1 if next-year net income is negative.
# 
# Target = 0 if next-year net income is non-negative.
# 
# Current-year financial ratios are matched with the actual
# financial outcome from the immediately following fiscal year.
# Observations with unavailable next-year net income are
# excluded from supervised model training.

# Create a DataFrame containing future net income
future_income = historical_outcomes[
    ["gvkey", "fyear", "ni", "fyr"]
].copy()

# Shift the future fiscal year backward
future_income["fyear"] = (
    future_income["fyear"] - 1
)

# Rename future variables
future_income = future_income.rename(columns={
    "ni": "next_year_ni",
    "fyr": "next_fyr"
})

# Match current ratios with next-year net income
df_model = df_model.merge(
    future_income,
    on=["gvkey", "fyear"],
    how="left",
    validate="one_to_one"
)

# Exclude mismatched fiscal year-end months
valid_outcome = (
    df_model["next_year_ni"].notna() &
    (df_model["fyr"] == df_model["next_fyr"])
)

# Construct the binary dependent variable
df_model["target"] = np.where(
    valid_outcome,
    (df_model["next_year_ni"] < 0).astype(int),
    np.nan
)

print("Dependent variable constructed.")
print("Valid target observations:",
      df_model["target"].notna().sum())
print("Unavailable target observations:",
      df_model["target"].isna().sum())


# Retain fiscal years eligible for model development
df_labeled = df_model[
    df_model["fyear"].between(2005, 2024) &
    df_model["target"].notna()
].copy()

# Convert the dependent variable to integer
df_labeled["target"] = (
    df_labeled["target"].astype(int)
)

print("Labeled observations:", len(df_labeled))
print("Unique companies:", df_labeled["gvkey"].nunique())

print("Earliest fiscal year:",
      df_labeled["fyear"].min())

print("Latest fiscal year:",
      df_labeled["fyear"].max())


# ### 6.1. Dependent Variable Distribution

# Calculate target distribution
target_summary = pd.DataFrame({
    "Count":
        df_labeled["target"].value_counts().sort_index(),

    "Percentage":
        df_labeled["target"]
        .value_counts(normalize=True)
        .sort_index() * 100
})

target_summary.index = [
    "Non-Negative Net Income (0)",
    "Negative Net Income (1)"
]

display(target_summary.round(2))

# Visualize dependent variable distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df_labeled,
    x="target"
)

plt.xticks(
    [0, 1],
    ["Non-Negative NI", "Negative NI"]
)

plt.title("Next-Year Net Income Distribution")
plt.xlabel("Financial Outcome")
plt.ylabel("Number of Observations")

plt.tight_layout()
plt.show()


# ## 7. Model Specification
# 
# Model 1 uses the six financial ratios from the original
# project proposal.
# 
# Model 2 replaces Net Profit Margin with Revenue Growth
# to incorporate business momentum and reduce overlapping
# information among ROA, Profit Margin, and Asset Turnover.
# 
# An ROA-only model is used as a predictive benchmark.

# Benchmark Model: ROA only
benchmark_features = [
    "roa"
]

# Model 1: Original proposal
model1_features = [
    "debt_to_assets",
    "roa",
    "profit_margin",
    "asset_turnover",
    "interest_coverage",
    "ocf_to_assets"
]

# Model 2: Revised specification
model2_features = [
    "debt_to_assets",
    "roa",
    "revenue_growth",
    "asset_turnover",
    "interest_coverage",
    "ocf_to_assets"
]

print("Benchmark Model:", benchmark_features)
print("\nModel 1:", model1_features)
print("\nModel 2:", model2_features)


# Model 1 eligible observations
df_model1 = df_labeled.dropna(
    subset=model1_features + ["target"]
).copy()

# Model 2 eligible observations
df_model2 = df_labeled.dropna(
    subset=model2_features + ["target"]
).copy()

# Common sample for fair model comparison
df_common = df_labeled.dropna(
    subset=all_features + ["target"]
).copy()

# Summarize model sample availability
sample_summary = pd.DataFrame({
    "Dataset": [
        "Labeled Dataset",
        "Model 1 Eligible",
        "Model 2 Eligible",
        "Common Comparison Sample"
    ],

    "Observations": [
        len(df_labeled),
        len(df_model1),
        len(df_model2),
        len(df_common)
    ],

    "Unique Companies": [
        df_labeled["gvkey"].nunique(),
        df_model1["gvkey"].nunique(),
        df_model2["gvkey"].nunique(),
        df_common["gvkey"].nunique()
    ],

    "Negative NI Rate (%)": [
        df_labeled["target"].mean() * 100,
        df_model1["target"].mean() * 100,
        df_model2["target"].mean() * 100,
        df_common["target"].mean() * 100
    ]
})

display(sample_summary.round(2))

print("Common sample duplicate company-years:",
      df_common.duplicated(["gvkey", "fyear"]).sum())


# ## 8. Training, Validation and Testing Split
# 
# The dataset is divided chronologically to evaluate the
# model's ability to predict future financial outcomes.
# 
# The training sample estimates model parameters.
# The validation sample compares model specifications.
# The testing sample evaluates out-of-sample performance.
# 
# Boundary years are excluded to prevent overlapping
# outcome years at the sample transitions.

# Create chronological training, validation and test samples
train_df = df_common[
    df_common["fyear"].between(2005, 2017)
].copy()

val_df = df_common[
    df_common["fyear"].between(2019, 2020)
].copy()

test_df = df_common[
    df_common["fyear"].between(2022, 2024)
].copy()

# Summarize each sample
split_summary = pd.DataFrame({
    "Sample": [
        "Training",
        "Validation",
        "Testing"
    ],
    "Start Year": [
        train_df["fyear"].min(),
        val_df["fyear"].min(),
        test_df["fyear"].min()
    ],
    "End Year": [
        train_df["fyear"].max(),
        val_df["fyear"].max(),
        test_df["fyear"].max()
    ],
    "Observations": [
        len(train_df),
        len(val_df),
        len(test_df)
    ],
    "Unique Companies": [
        train_df["gvkey"].nunique(),
        val_df["gvkey"].nunique(),
        test_df["gvkey"].nunique()
    ],
    "Negative NI Rate (%)": [
        train_df["target"].mean() * 100,
        val_df["target"].mean() * 100,
        test_df["target"].mean() * 100
    ]
})

display(split_summary.round(2))

print("Total observations used:",
      len(train_df) + len(val_df) + len(test_df))

print("Observations excluded for boundary gaps:",
      len(df_common) -
      len(train_df) -
      len(val_df) -
      len(test_df))


# ## 9. Outlier Treatment
# 
# Financial ratios are winsorized at the 1st and 99th
# percentiles to reduce the influence of extreme values.
# 
# Percentile boundaries are estimated exclusively from
# the training sample and subsequently applied to the
# validation and testing samples.

# Calculate winsorization boundaries
# Using training data only

lower_bounds = train_df[all_features].quantile(0.01)
upper_bounds = train_df[all_features].quantile(0.99)

# Display boundaries
winsor_bounds = pd.DataFrame({
    "Lower Bound (1%)": lower_bounds,
    "Upper Bound (99%)": upper_bounds
})

display(winsor_bounds.round(4))


# Create winsorized datasets
train_w = train_df.copy()
val_w = val_df.copy()
test_w = test_df.copy()

# Apply training-sample boundaries
for feature in all_features:

    train_w[feature] = train_w[feature].clip(
        lower=lower_bounds[feature],
        upper=upper_bounds[feature]
    )

    val_w[feature] = val_w[feature].clip(
        lower=lower_bounds[feature],
        upper=upper_bounds[feature]
    )

    test_w[feature] = test_w[feature].clip(
        lower=lower_bounds[feature],
        upper=upper_bounds[feature]
    )

print("Winsorization completed.")

# Verify training sample statistics
display(
    train_w[all_features].describe().round(4)
)


# ## 10. Correlation and Multicollinearity Analysis
# 
# A correlation matrix and Variance Inflation Factor (VIF)
# analysis are used to examine relationships among the
# financial ratios.
# 
# The analysis is conducted using the training sample
# to avoid influencing model selection with future data.

# Calculate correlation matrix
correlation_matrix = train_w[
    all_features
].corr()

# Visualize financial ratio correlations
plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Financial Ratio Correlation Matrix")
plt.tight_layout()
plt.show()


# Calculate correlation with next-year negative NI
target_correlation = train_w[
    all_features + ["target"]
].corr()["target"].drop("target")

target_correlation = target_correlation.sort_values()

display(
    target_correlation.to_frame(
        "Correlation with Negative NI"
    ).round(4)
)

# Visualize results
plt.figure(figsize=(9, 5))

target_correlation.plot(
    kind="barh",
    color=[
        "indianred" if x > 0 else "steelblue"
        for x in target_correlation
    ]
)

plt.axvline(0, color="black", linewidth=1)
plt.title("Financial Ratios vs. Next-Year Negative NI")
plt.xlabel("Pearson Correlation")
plt.tight_layout()
plt.show()


from statsmodels.tools.tools import add_constant

# Define function to calculate VIF
def calculate_vif(data, features):

    X = data[features]

    # Standardize financial ratios
    X_scaled = StandardScaler().fit_transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=features
    )

    # Add regression intercept
    X_scaled = add_constant(X_scaled)

    vif_table = pd.DataFrame({
        "Variable": features,
        "VIF": [
            variance_inflation_factor(X_scaled.values, i)
            for i in range(1, len(features) + 1)
        ]
    })

    return vif_table.sort_values(
        "VIF", ascending=False
    )

# Model 1 VIF
print("Model 1: Original Specification")
display(
    calculate_vif(
        train_w,
        model1_features
    ).round(3)
)

# Model 2 VIF
print("Model 2: Revised Specification")
display(
    calculate_vif(
        train_w,
        model2_features
    ).round(3)
)


# ## 11. Logistic Regression Model Training
# 
# Three logistic regression models are estimated using
# the historical training sample.
# 
# All models use standardized financial ratios and L2
# regularization. Standardization parameters are estimated
# using training observations only.

# Define model specifications
model_specs = {
    "Benchmark (ROA Only)": benchmark_features,
    "Model 1 (Original)": model1_features,
    "Model 2 (Revised)": model2_features
}

# Dictionary to store trained models
trained_models = {}

# Train each logistic regression model
for model_name, features in model_specs.items():

    # Define independent and dependent variables
    X_train = train_w[features]
    y_train = train_w["target"]

    # Create machine learning pipeline
    model = Pipeline([
        ("scaler", StandardScaler()),

        ("logistic", LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=420
        ))
    ])

    # Train the model
    model.fit(X_train, y_train)

    # Store trained model
    trained_models[model_name] = model

    print(f"{model_name}: Training completed.")


# ## 12. Model Evaluation and Comparison

# Define model evaluation function
def evaluate_model(model, data, features,
                   threshold=0.50):

    X = data[features]
    y = data["target"]

    # Predict probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Convert probabilities into classifications
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate performance metrics
    results = {
        "Accuracy": accuracy_score(y, predictions),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y, predictions, zero_division=0
        ),

        "F1 Score": f1_score(
            y, predictions, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y, probabilities
        ),

        "Average Precision": average_precision_score(
            y, probabilities
        ),

        "Brier Score": brier_score_loss(
            y, probabilities
        )
    }

    return results


# Evaluate all models on the validation sample
validation_results = {}

for model_name, features in model_specs.items():

    validation_results[model_name] = evaluate_model(
        trained_models[model_name],
        val_w,
        features
    )

# Create comparison table
validation_table = pd.DataFrame(
    validation_results
).T

validation_table = validation_table.sort_values(
    "ROC-AUC",
    ascending=False
)

display(validation_table.round(4))


# Actual validation outcomes
y_val = val_w["target"]

# Majority class estimated from training data
majority_class = int(
    train_w["target"].mode().iloc[0]
)

majority_predictions = np.full(
    len(y_val), majority_class
)

# Earnings persistence benchmark
# Predict next-year loss if current-year NI is negative
persistence_predictions = (
    val_w["ni"] < 0
).astype(int)

# Compare naive benchmarks
naive_results = pd.DataFrame({
    "Majority Class": {
        "Accuracy": accuracy_score(
            y_val, majority_predictions
        ),
        "Recall": recall_score(
            y_val, majority_predictions,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, majority_predictions,
            zero_division=0
        )
    },
    "Earnings Persistence": {
        "Accuracy": accuracy_score(
            y_val, persistence_predictions
        ),
        "Recall": recall_score(
            y_val, persistence_predictions,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, persistence_predictions,
            zero_division=0
        )
    }
}).T

display(naive_results.round(4))


# Plot ROC curves for validation sample
plt.figure(figsize=(9, 6))

for model_name, features in model_specs.items():

    model = trained_models[model_name]

    probabilities = model.predict_proba(
        val_w[features]
    )[:, 1]

    fpr, tpr, thresholds = roc_curve(
        val_w["target"],
        probabilities
    )

    auc = roc_auc_score(
        val_w["target"],
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc:.3f})"
    )

# Random classification benchmark
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison – Validation Sample")
plt.legend(loc="lower right")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# ### 12.1. Regression Coefficient Analysis
# 
# Standardized logistic regression coefficients are
# examined to understand the direction and relative
# magnitude of each financial ratio's association
# with next-year negative net income.

# Extract model coefficients
coefficient_tables = {}

for model_name, features in model_specs.items():

    model = trained_models[model_name]

    coefficients = (
        model.named_steps["logistic"].coef_[0]
    )

    intercept = (
        model.named_steps["logistic"].intercept_[0]
    )

    coefficient_table = pd.DataFrame({
        "Financial Ratio": features,
        "Coefficient": coefficients,
        "Odds Ratio": np.exp(coefficients),
        "Absolute Coefficient": np.abs(coefficients)
    })

    coefficient_table = coefficient_table.sort_values(
        "Absolute Coefficient",
        ascending=False
    )

    coefficient_tables[model_name] = coefficient_table

    print(f"\n{model_name}")
    print("Intercept:", round(intercept, 4))

    display(coefficient_table.round(4))


# Visualize coefficients for Model 1 and Model 2
for model_name in [
    "Model 1 (Original)",
    "Model 2 (Revised)"
]:

    coef_df = coefficient_tables[model_name].sort_values(
        "Coefficient"
    )

    plt.figure(figsize=(9, 5))

    plt.barh(
        coef_df["Financial Ratio"],
        coef_df["Coefficient"],
        color=[
            "indianred" if x > 0 else "steelblue"
            for x in coef_df["Coefficient"]
        ]
    )

    plt.axvline(0, color="black", linewidth=1)
    plt.title(f"Standardized Coefficients – {model_name}")
    plt.xlabel("Logistic Regression Coefficient")
    plt.tight_layout()
    plt.show()


# ## 13. Classification Threshold Optimization
# 
# The default classification threshold of 0.50 may not
# provide the optimal balance between precision and recall.
# 
# Alternative classification thresholds are evaluated
# using the validation sample.
# 
# The threshold that maximizes the F1-score is selected
# for each logistic regression specification.
# 
# The testing sample remains excluded from all model
# selection and threshold optimization procedures.

# Define candidate classification thresholds
thresholds = np.arange(0.05, 0.951, 0.01)

# Store threshold evaluation results
threshold_results = []

# Evaluate each model at alternative thresholds
for model_name, features in model_specs.items():

    model = trained_models[model_name]

    probabilities = model.predict_proba(
        val_w[features]
    )[:, 1]

    y_true = val_w["target"]

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        threshold_results.append({
            "Model": model_name,
            "Threshold": round(float(threshold), 2),
            "Accuracy": accuracy_score(
                y_true, predictions
            ),
            "Precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_true, predictions, zero_division=0
            )
        })

threshold_table = pd.DataFrame(threshold_results)

print("Threshold optimization completed.")


# Select the threshold maximizing validation F1-score
optimal_thresholds = (
    threshold_table
    .sort_values(
        ["F1 Score", "Threshold"],
        ascending=[False, False]
    )
    .groupby("Model", sort=False)
    .head(1)
    .reset_index(drop=True)
)

display(optimal_thresholds.round(4))


# Focus on Model 2
model2_thresholds = threshold_table[
    threshold_table["Model"] == "Model 2 (Revised)"
]

model2_best = optimal_thresholds[
    optimal_thresholds["Model"] == "Model 2 (Revised)"
].iloc[0]

# Plot performance across thresholds
plt.figure(figsize=(10, 6))

for metric in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]:

    plt.plot(
        model2_thresholds["Threshold"],
        model2_thresholds[metric],
        linewidth=2,
        label=metric
    )

# Default classification threshold
plt.axvline(
    0.50,
    color="gray",
    linestyle="--",
    label="Default Threshold (0.50)"
)

# Optimized threshold
plt.axvline(
    model2_best["Threshold"],
    color="black",
    linestyle="--",
    label=(
        f"Optimal Threshold "
        f"({model2_best['Threshold']:.2f})"
    )
)

plt.xlabel("Classification Threshold")
plt.ylabel("Performance")
plt.title(
    "Model 2: Classification Threshold Optimization"
)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# ## 14. Final Model Selection
# 
# The logistic regression specifications are compared
# using their optimized classification thresholds.
# 
# ROC-AUC is the primary model selection criterion,
# supplemented by F1-score, recall, precision, and
# probability prediction performance.
# 
# Performance is also compared against the majority-class
# and earnings persistence benchmarks.

# Create optimized validation performance table
optimized_results = {}

for model_name, features in model_specs.items():

    best_threshold = optimal_thresholds.loc[
        optimal_thresholds["Model"] == model_name,
        "Threshold"
    ].iloc[0]

    results = evaluate_model(
        trained_models[model_name],
        val_w,
        features,
        threshold=best_threshold
    )

    results["Threshold"] = best_threshold

    optimized_results[model_name] = results

optimized_validation_table = pd.DataFrame(
    optimized_results
).T

optimized_validation_table = (
    optimized_validation_table.sort_values(
        "ROC-AUC",
        ascending=False
    )
)

display(optimized_validation_table.round(4))


# Select classification metrics
comparison_metrics = [
    "Accuracy",
    "Recall",
    "F1 Score"
]

# Combine logistic models and naive benchmarks
final_validation_comparison = pd.concat([
    optimized_validation_table[comparison_metrics],
    naive_results[comparison_metrics]
])

display(
    final_validation_comparison.round(4)
)

# Visualize classification performance
final_validation_comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title(
    "Optimized Validation Performance Comparison"
)

plt.ylabel("Performance")
plt.ylim(0, 1)
plt.xticks(rotation=20, ha="right")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# Evaluate discrimination of the persistence rule
persistence_auc = roc_auc_score(
    val_w["target"],
    persistence_predictions
)

print(
    "Earnings Persistence ROC-AUC:",
    round(persistence_auc, 4)
)

print("\nLogistic Regression ROC-AUC:")

display(
    optimized_validation_table[
        ["ROC-AUC", "Average Precision", "Brier Score"]
    ].round(4)
)


# ### 14.1. Probability Calibration Analysis
# 
# Calibration curves compare predicted probabilities
# with actual frequencies of negative net income.
# 
# This analysis evaluates whether the model's estimated
# risk probabilities are consistent with observed
# financial outcomes in the validation sample.

from sklearn.calibration import calibration_curve

plt.figure(figsize=(8, 6))

for model_name, features in model_specs.items():

    probabilities = trained_models[
        model_name
    ].predict_proba(val_w[features])[:, 1]

    actual_rate, predicted_rate = calibration_curve(
        val_w["target"],
        probabilities,
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        predicted_rate,
        actual_rate,
        marker="o",
        linewidth=2,
        label=model_name
    )

# Perfect calibration reference
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Negative NI Rate")
plt.title("Probability Calibration – Validation Sample")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# Compare average probabilities with actual loss rates
calibration_summary = []

for model_name, features in model_specs.items():

    probabilities = trained_models[
        model_name
    ].predict_proba(val_w[features])[:, 1]

    calibration_summary.append({
        "Model": model_name,
        "Mean Predicted Probability (%)":
            probabilities.mean() * 100,
        "Actual Negative NI Rate (%)":
            val_w["target"].mean() * 100,
        "Brier Score":
            brier_score_loss(
                val_w["target"],
                probabilities
            )
    })

display(
    pd.DataFrame(calibration_summary).round(4)
)


# ## 15. Final Model Selection and Testing
# 
# Model 2 is selected as the final Financial Health
# Predictor based on its superior validation ROC-AUC,
# accuracy, Average Precision, and Brier Score.
# 
# The model uses the following six financial ratios:
# 
# 1. Debt-to-Assets
# 2. Return on Assets (ROA)
# 3. Revenue Growth
# 4. Asset Turnover
# 5. Adjusted Interest Coverage
# 6. Operating Cash Flow to Assets
# 
# A classification threshold of 0.35 is selected
# based on validation F1-score optimization.
# 
# The final model is evaluated using the previously
# untouched testing sample from fiscal years 2022–2024.

# Select the final model based on validation ROC-AUC
final_model_name = "Model 2 (Revised)"

# Retrieve the trained model and independent variables
final_model = trained_models[final_model_name]

final_features = model_specs[final_model_name]

# Retrieve the optimized classification threshold
final_threshold = float(
    optimal_thresholds.loc[
        optimal_thresholds["Model"] == final_model_name,
        "Threshold"
    ].iloc[0]
)

print("Selected Model:", final_model_name)

print("\nIndependent Variables:")

for i, feature in enumerate(final_features, 1):
    print(f"{i}. {feature}")

print(
    "\nClassification Threshold:",
    f"{final_threshold:.0%}"
)


# ### 15.1. Out-of-Sample Model Performance

# Evaluate the selected model on the untouched test sample
final_test_results = evaluate_model(
    final_model,
    test_w,
    final_features,
    threshold=final_threshold
)

# Display final testing performance
final_test_table = pd.DataFrame(
    final_test_results,
    index=["Financial Health Predictor"]
).T

display(final_test_table.round(4))

print("Testing observations:", len(test_w))

print(
    "Testing period:",
    test_w["fyear"].min(),
    "-",
    test_w["fyear"].max()
)

print(
    "Actual negative NI rate:",
    f"{test_w['target'].mean():.2%}"
)


# Evaluate the final model across all three samples
performance_comparison = {}

datasets = {
    "Training": train_w,
    "Validation": val_w,
    "Testing": test_w
}

for sample_name, sample_data in datasets.items():

    performance_comparison[sample_name] = evaluate_model(
        final_model,
        sample_data,
        final_features,
        threshold=final_threshold
    )

# Display performance comparison
performance_table = pd.DataFrame(
    performance_comparison
).T

display(performance_table.round(4))


# Select key performance metrics
plot_metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Plot model performance across samples
performance_table[plot_metrics].T.plot(
    kind="bar",
    figsize=(11, 6),
    color=["steelblue", "darkcyan", "slategray"]
)

plt.title("Financial Health Predictor: Model Performance")
plt.ylabel("Performance")
plt.ylim(0, 1)

plt.xticks(rotation=0)
plt.legend(title="Sample", loc="lower right")

plt.tight_layout()
plt.show()


# ### 15.2. Confusion Matrix Analysis

# Actual testing outcomes
y_test = test_w["target"]

# Predicted probabilities
test_probabilities = final_model.predict_proba(
    test_w[final_features]
)[:, 1]

# Predicted risk classifications
test_predictions = (
    test_probabilities >= final_threshold
).astype(int)

# Construct confusion matrix
cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# Visualize confusion matrix
plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt=",d",
    cmap="Blues",
    xticklabels=["Low Risk", "High Risk"],
    yticklabels=["Non-Negative NI", "Negative NI"]
)

plt.title("Financial Health Predictor: Test Confusion Matrix")
plt.xlabel("Predicted Classification")
plt.ylabel("Actual Financial Outcome")

plt.tight_layout()
plt.show()


# Display detailed classification results
print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=[
            "Non-Negative Net Income",
            "Negative Net Income"
        ],
        digits=4,
        zero_division=0
    )
)

# Calculate specificity and false negative rate
specificity = tn / (tn + fp)

false_negative_rate = fn / (fn + tp)

print(f"Specificity: {specificity:.2%}")

print(
    f"False Negative Rate: "
    f"{false_negative_rate:.2%}"
)


# ### 15.3. Out-of-Sample Benchmark Comparison
# 
# The selected Financial Health Predictor is compared
# against alternative logistic regression specifications
# and simple financial forecasting benchmarks.
# 
# All model specifications and classification thresholds
# are determined before examining testing performance.

# Store test performance
test_comparison = {}

# Evaluate previously trained logistic regression models
for model_name, features in model_specs.items():

    threshold = float(
        optimal_thresholds.loc[
            optimal_thresholds["Model"] == model_name,
            "Threshold"
        ].iloc[0]
    )

    test_comparison[model_name] = evaluate_model(
        trained_models[model_name],
        test_w,
        features,
        threshold=threshold
    )

# Majority-class benchmark
majority_test_predictions = np.full(
    len(y_test),
    majority_class
)

# Earnings persistence benchmark
persistence_test_predictions = (
    test_w["ni"] < 0
).astype(int)

# Compare simple classification benchmarks
for name, predictions in {
    "Majority Class": majority_test_predictions,
    "Earnings Persistence": persistence_test_predictions
}.items():

    test_comparison[name] = {
        "Accuracy": accuracy_score(
            y_test, predictions
        ),

        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test, predictions
        )
    }

# Display final comparison
test_comparison_table = pd.DataFrame(
    test_comparison
).T

display(test_comparison_table.round(4))


# Plot test sample ROC curves
plt.figure(figsize=(9, 6))

for model_name, features in model_specs.items():

    probabilities = trained_models[
        model_name
    ].predict_proba(test_w[features])[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc:.3f})"
    )

# Random classifier reference
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curves – Out-of-Sample Testing")

plt.legend(loc="lower right")
plt.grid(alpha=0.2)

plt.tight_layout()
plt.show()


# ### 15.4. Financial Risk Group Analysis
# 
# Testing observations are divided into five groups
# according to their predicted probabilities of
# next-year negative net income.
# 
# The observed loss rate in each group is examined
# to evaluate the model's practical ability to rank
# companies by financial risk.

# Create a risk evaluation DataFrame
risk_analysis = pd.DataFrame({
    "predicted_probability": test_probabilities,
    "actual_outcome": y_test.to_numpy()
})

# Divide observations into five probability groups
risk_analysis["risk_group"] = pd.qcut(
    risk_analysis["predicted_probability"],
    q=5,
    duplicates="drop"
)

# Summarize predicted and observed financial risk
risk_group_summary = (
    risk_analysis.groupby(
        "risk_group",
        observed=True
    )
    .agg(
        Observations=("actual_outcome", "size"),

        Predicted_Loss_Rate=(
            "predicted_probability", "mean"
        ),

        Actual_Loss_Rate=(
            "actual_outcome", "mean"
        )
    )
    .reset_index()
)

# Rename groups
risk_group_summary["Risk Group"] = [
    f"Q{i + 1}"
    for i in range(len(risk_group_summary))
]

# Convert probabilities to percentages
risk_group_summary["Predicted_Loss_Rate"] *= 100
risk_group_summary["Actual_Loss_Rate"] *= 100

display(risk_group_summary.round(2))


# Compare predicted and observed loss rates
risk_group_summary.set_index(
    "Risk Group"
)[
    ["Predicted_Loss_Rate", "Actual_Loss_Rate"]
].plot(
    kind="bar",
    figsize=(10, 6),
    color=["steelblue", "indianred"]
)

plt.title("Predicted vs. Actual Negative Net Income by Risk Group")
plt.xlabel("Risk Group: Lowest to Highest")
plt.ylabel("Negative Net Income Rate (%)")

plt.xticks(rotation=0)

plt.legend([
    "Predicted Loss Rate",
    "Actual Loss Rate"
])

plt.tight_layout()
plt.show()


# ## 16. Final Model Export
# 
# The trained logistic regression model and preprocessing
# parameters are exported for deployment in Streamlit.
# 
# Exported parameters include the model coefficients,
# intercept, standardization parameters, winsorization
# boundaries, classification threshold, and performance
# metrics.
# 
# No individual Compustat financial statement records
# are included in the exported model files.

# Retrieve trained preprocessing and regression components
scaler = final_model.named_steps["scaler"]

logistic = final_model.named_steps["logistic"]

# Store model parameters
model_parameters = {
    "model_name": "Financial Health Predictor",

    "model_specification": final_model_name,

    "target": "Negative net income in the following fiscal year",

    "features": list(final_features),

    "coefficients": {
        feature: float(coef)
        for feature, coef in zip(
            final_features,
            logistic.coef_[0]
        )
    },

    "intercept": float(
        logistic.intercept_[0]
    ),

    "scaler_mean": {
        feature: float(mean)
        for feature, mean in zip(
            final_features,
            scaler.mean_
        )
    },

    "scaler_scale": {
        feature: float(scale)
        for feature, scale in zip(
            final_features,
            scaler.scale_
        )
    },

    "lower_bounds": {
        feature: float(lower_bounds[feature])
        for feature in final_features
    },

    "upper_bounds": {
        feature: float(upper_bounds[feature])
        for feature in final_features
    },

    "classification_threshold": final_threshold,

    "interest_expense_floor": float(
        interest_floor
    ),

    "training_years": [2005, 2017],

    "validation_years": [2019, 2020],

    "testing_years": [2022, 2024],

    "training_observations": len(train_w),

    "validation_observations": len(val_w),

    "testing_observations": len(test_w),

    "validation_metrics": {
        key: float(value)
        for key, value in
        optimized_results[final_model_name].items()
    },

    "testing_metrics": {
        key: float(value)
        for key, value in final_test_results.items()
    }
}

# Export parameters as JSON
with open("model_parameters.json", "w") as f:

    json.dump(
        model_parameters,
        f,
        indent=4,
        allow_nan=False
    )

print("Model parameters exported successfully.")


# Export trained model and preprocessing parameters
model_bundle = {
    "model": final_model,

    "features": final_features,

    "lower_bounds": {
        feature: float(lower_bounds[feature])
        for feature in final_features
    },

    "upper_bounds": {
        feature: float(upper_bounds[feature])
        for feature in final_features
    },

    "threshold": final_threshold,

    "interest_floor": interest_floor
}

joblib.dump(
    model_bundle,
    "financial_health_model.pkl"
)

print("Python model exported successfully.")


# ### 16.1. Model Export Verification
# 
# The exported logistic regression parameters are used
# to reconstruct predicted probabilities.
# 
# The reconstructed probabilities are compared against
# the original scikit-learn predictions to verify the
# accuracy of the deployment methodology.

# Load exported JSON parameters
with open("model_parameters.json", "r") as f:

    exported_model = json.load(f)

# Define prediction function using exported parameters
def predict_from_json(raw_features, parameters):

    score = parameters["intercept"]

    for feature in parameters["features"]:

        raw_value = float(raw_features[feature])

        # Validate feature value
        if not np.isfinite(raw_value):
            raise ValueError(
                f"Invalid value for {feature}"
            )

        # Apply winsorization
        clipped_value = np.clip(
            raw_value,
            parameters["lower_bounds"][feature],
            parameters["upper_bounds"][feature]
        )

        # Apply standardization
        standardized_value = (
            clipped_value -
            parameters["scaler_mean"][feature]
        ) / parameters["scaler_scale"][feature]

        # Apply logistic regression coefficient
        score += (
            parameters["coefficients"][feature]
            * standardized_value
        )

    # Convert score to probability
    probability = 1 / (
        1 + np.exp(-np.clip(score, -700, 700))
    )

    return float(probability)

print("JSON prediction function created.")


# Test exported parameters using raw testing features
json_predictions = test_df[
    final_features
].apply(
    lambda row: predict_from_json(
        row,
        exported_model
    ),
    axis=1
).to_numpy()

# Calculate differences from scikit-learn predictions
prediction_difference = np.abs(
    json_predictions - test_probabilities
)

max_difference = prediction_difference.max()

mean_difference = prediction_difference.mean()

print(
    "Maximum prediction difference:",
    max_difference
)

print(
    "Mean prediction difference:",
    mean_difference
)

# Verify that the predictions are equivalent
assert np.allclose(
    json_predictions,
    test_probabilities,
    atol=1e-10,
    rtol=1e-10
), "Model export verification failed."

print(
    "\nSUCCESS: Exported model predictions match "
    "the original model."
)


from google.colab import files

# Download model parameters
files.download("model_parameters.json")


# Download the backup Python model
files.download("financial_health_model.pkl")
