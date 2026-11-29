# # AC420 Final Project: Yahoo Finance Integration
# 
# ## Objective
# 
# This notebook integrates the previously trained
# Financial Health Predictor with publicly available
# financial statement data from Yahoo Finance.
# 
# The application retrieves annual financial statements,
# calculates six financial ratios, and estimates the
# probability of negative net income in the following
# fiscal year using the exported logistic regression model.
# 
# No raw WRDS Compustat data is required in this notebook.

get_ipython().run_line_magic('pip', 'install -q yfinance')


# Import required libraries
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import json

print("All libraries imported successfully.")
print("yfinance version:", yf.__version__)


# ## 1. Import Trained Model Parameters

from google.colab import files

uploaded = files.upload()


# Load the trained model parameters
with open("model_parameters.json", "r") as f:

    model_parameters = json.load(f)

# Verify model information
print("Model:", model_parameters["model_name"])

print(
    "Specification:",
    model_parameters["model_specification"]
)

print(
    "Prediction Target:",
    model_parameters["target"]
)

print(
    "Classification Threshold:",
    f"{model_parameters['classification_threshold']:.0%}"
)

print("\nRequired Financial Ratios:")

for feature in model_parameters["features"]:
    print("-", feature)


# ## 2. Retrieve Yahoo Finance Data

# Select a company
ticker_symbol = "AAPL"

# Create Yahoo Finance ticker object
company = yf.Ticker(ticker_symbol)

# Retrieve company information
company_info = company.info

print("Ticker:", ticker_symbol)

print(
    "Company Name:",
    company_info.get("longName", "Unavailable")
)

print(
    "Sector:",
    company_info.get("sector", "Unavailable")
)

print(
    "Industry:",
    company_info.get("industry", "Unavailable")
)

print(
    "Country:",
    company_info.get("country", "Unavailable")
)


# Retrieve annual financial statements
income_statement = company.income_stmt

balance_sheet = company.balance_sheet

cash_flow = company.cashflow

# Verify successful data retrieval
print("Income Statement:", income_statement.shape)

print("Balance Sheet:", balance_sheet.shape)

print("Cash Flow Statement:", cash_flow.shape)

# Check available fiscal periods
print("\nIncome Statement Dates:")
print(income_statement.columns)

print("\nBalance Sheet Dates:")
print(balance_sheet.columns)

print("\nCash Flow Statement Dates:")
print(cash_flow.columns)


print("ANNUAL INCOME STATEMENT")
display(income_statement)

print("\nANNUAL BALANCE SHEET")
display(balance_sheet)

print("\nANNUAL CASH FLOW STATEMENT")
display(cash_flow)


# ## 3. Financial Statement Variable Mapping

# Check available income statement accounts
print("INCOME STATEMENT VARIABLES")

for account in income_statement.index:
    print(account)

# Check available balance sheet accounts
print("\nBALANCE SHEET VARIABLES")

for account in balance_sheet.index:
    print(account)

# Check available cash flow statement accounts
print("\nCASH FLOW STATEMENT VARIABLES")

for account in cash_flow.index:
    print(account)


# Required income statement accounts
required_income = [
    "Net Income",
    "Total Revenue",
    "EBIT",
    "Interest Expense"
]

# Required balance sheet accounts
required_balance = [
    "Total Assets",
    "Current Debt",
    "Long Term Debt",
    "Total Debt"
]

# Required cash flow accounts
required_cashflow = [
    "Operating Cash Flow"
]

# Check availability of financial accounts
availability = []

for statement, accounts, statement_name in [
    (income_statement, required_income, "Income Statement"),
    (balance_sheet, required_balance, "Balance Sheet"),
    (cash_flow, required_cashflow, "Cash Flow Statement")
]:

    for account in accounts:

        availability.append({
            "Statement": statement_name,
            "Financial Account": account,
            "Available": account in statement.index
        })

availability_table = pd.DataFrame(availability)

display(availability_table)


# Identify dates available across all three statements
common_dates = (
    set(income_statement.columns)
    & set(balance_sheet.columns)
    & set(cash_flow.columns)
)

# Sort fiscal periods from newest to oldest
common_dates = sorted(
    common_dates,
    reverse=True
)

print("Common Financial Statement Dates:")

for date in common_dates:
    print(date)

# Ensure at least one common fiscal period exists
if len(common_dates) == 0:
    raise ValueError(
        "No matching annual financial statement dates."
    )

latest_date = common_dates[0]

print("\nLatest Common Fiscal Period:", latest_date)


# Find the immediately preceding annual period
prior_candidates = [
    date
    for date in income_statement.columns
    if 350 <= (latest_date - date).days <= 380
]

if len(prior_candidates) == 0:

    prior_date = None

    print("Comparable prior-year revenue is unavailable.")

else:

    prior_date = min(
        prior_candidates,
        key=lambda date: abs(
            (latest_date - date).days - 365
        )
    )

    print("Latest Fiscal Period:", latest_date)
    print("Prior Fiscal Period:", prior_date)


# ## 4. Extract Financial Statement Accounts

# Function to retrieve a financial account
def get_financial_value(statement, account, date):

    if date is None:
        return np.nan

    if account not in statement.index:
        return np.nan

    if date not in statement.columns:
        return np.nan

    value = statement.loc[account, date]

    if pd.isna(value):
        return np.nan

    return float(value)


# Balance sheet accounts
total_assets = get_financial_value(
    balance_sheet, "Total Assets", latest_date
)

short_term_debt = get_financial_value(
    balance_sheet, "Current Debt", latest_date
)

long_term_debt = get_financial_value(
    balance_sheet, "Long Term Debt", latest_date
)

reported_total_debt = get_financial_value(
    balance_sheet, "Total Debt", latest_date
)

# Income statement accounts
net_income = get_financial_value(
    income_statement, "Net Income", latest_date
)

revenue = get_financial_value(
    income_statement, "Total Revenue", latest_date
)

prior_revenue = get_financial_value(
    income_statement, "Total Revenue", prior_date
)

ebit = get_financial_value(
    income_statement, "EBIT", latest_date
)

interest_expense = get_financial_value(
    income_statement, "Interest Expense", latest_date
)

# Cash flow statement accounts
operating_cash_flow = get_financial_value(
    cash_flow, "Operating Cash Flow", latest_date
)


# Organize extracted financial data
financial_data = {
    "Total Assets": total_assets,
    "Short-Term Debt": short_term_debt,
    "Long-Term Debt": long_term_debt,
    "Reported Total Debt": reported_total_debt,
    "Net Income": net_income,
    "Current Revenue": revenue,
    "Prior-Year Revenue": prior_revenue,
    "EBIT": ebit,
    "Interest Expense": interest_expense,
    "Operating Cash Flow": operating_cash_flow
}

financial_data_table = pd.DataFrame(
    financial_data.items(),
    columns=["Financial Account", "Amount"]
)

# Convert to millions for easier interpretation
financial_data_table["Amount (Millions)"] = (
    financial_data_table["Amount"] / 1_000_000
)

display(
    financial_data_table[
        ["Financial Account", "Amount (Millions)"]
    ].round(2)
)


# ## 5. Financial Data Validation and Missing Values

# Investigate alternative interest expense fields

interest_fields = [
    "Interest Expense",
    "Interest Expense Non Operating",
    "Net Interest Income",
    "Net Non Operating Interest Income Expense",
    "Interest Income"
]

available_interest_fields = [
    field for field in interest_fields
    if field in income_statement.index
]

display(
    income_statement.loc[
        available_interest_fields
    ] / 1_000_000
)


# Retrieve the first valid value from candidate accounts

def get_first_available(statement, accounts, date):

    for account in accounts:

        value = get_financial_value(
            statement, account, date
        )

        if np.isfinite(value):

            return value, account

    return np.nan, "Unavailable"


# ## 6. Financial Ratio Calculation

def extract_total_debt(balance_sheet, fiscal_date):

    short_debt = get_financial_value(
        balance_sheet,
        "Current Debt",
        fiscal_date
    )

    long_debt = get_financial_value(
        balance_sheet,
        "Long Term Debt",
        fiscal_date
    )

    reported_debt = get_financial_value(
        balance_sheet,
        "Total Debt",
        fiscal_date
    )

    # Method 1: Preferred debt calculation
    if (
        np.isfinite(short_debt)
        and np.isfinite(long_debt)
        and short_debt >= 0
        and long_debt >= 0
    ):

        return (
            short_debt + long_debt,
            "Current Debt + Long Term Debt"
        )

    # Method 2: Reported total debt fallback
    if (
        np.isfinite(reported_debt)
        and reported_debt >= 0
    ):

        return (
            reported_debt,
            "Reported Total Debt (Fallback)"
        )

    # Method 3: Insufficient information
    return np.nan, "Unavailable"


def calculate_financial_ratios(
    income_statement,
    balance_sheet,
    cash_flow,
    fiscal_date,
    parameters
):

    # Initialize financial ratios
    ratios = {
        feature: np.nan
        for feature in parameters["features"]
    }

    # Retrieve balance sheet accounts
    assets = get_financial_value(
        balance_sheet, "Total Assets", fiscal_date
    )

    short_debt = get_financial_value(
        balance_sheet, "Current Debt", fiscal_date
    )

    long_debt = get_financial_value(
        balance_sheet, "Long Term Debt", fiscal_date
    )

    # Retrieve income statement accounts
    net_income = get_financial_value(
        income_statement, "Net Income", fiscal_date
    )

    sales = get_financial_value(
        income_statement, "Total Revenue", fiscal_date
    )

    ebit = get_financial_value(
        income_statement, "EBIT", fiscal_date
    )

    interest, interest_source = get_first_available(
        income_statement,
        [
            "Interest Expense",
            "Interest Expense Non Operating"
        ],
        fiscal_date
    )

    # Retrieve operating cash flow
    ocf = get_financial_value(
        cash_flow, "Operating Cash Flow", fiscal_date
    )

    # Identify preceding fiscal period
    prior_dates = [
        date for date in income_statement.columns
        if 350 <= (fiscal_date - date).days <= 380
    ]

    prior_date = min(
        prior_dates,
        key=lambda date: abs(
            (fiscal_date - date).days - 365
        )
    ) if prior_dates else None

    prior_sales = get_financial_value(
        income_statement,
        "Total Revenue",
        prior_date
    )

    # Validate total assets
    valid_assets = (
        np.isfinite(assets) and assets > 0
    )

    # 1. Debt-to-Assets
    total_debt, debt_source = extract_total_debt(
        balance_sheet,
        fiscal_date
    )

    if valid_assets and np.isfinite(total_debt):

        ratios["debt_to_assets"] = (
            total_debt / assets
        )

    # 2. Return on Assets (ROA)
    if valid_assets and np.isfinite(net_income):

        ratios["roa"] = net_income / assets

    # 3. Revenue Growth
    if (
        np.isfinite(sales)
        and np.isfinite(prior_sales)
        and sales >= 0
        and prior_sales > 0
    ):

        ratios["revenue_growth"] = (
            sales - prior_sales
        ) / prior_sales

    # 4. Asset Turnover
    if (
        valid_assets
        and np.isfinite(sales)
        and sales >= 0
    ):

        ratios["asset_turnover"] = sales / assets

    # 5. Adjusted Interest Coverage
    if (
        valid_assets
        and np.isfinite(ebit)
        and np.isfinite(interest)
        and interest >= 0
    ):

        minimum_interest = (
            parameters["interest_expense_floor"]
            * assets
        )

        ratios["interest_coverage"] = (
            ebit / max(interest, minimum_interest)
        )

    # 6. Operating Cash Flow to Assets
    if valid_assets and np.isfinite(ocf):

        ratios["ocf_to_assets"] = ocf / assets

    # Store underlying accounting information
    accounts = {
        "Total Assets": assets,
        "Short-Term Debt": short_debt,
        "Long-Term Debt": long_debt,
        "Total Debt Used": total_debt,
        "Net Income": net_income,
        "Revenue": sales,
        "Prior-Year Revenue": prior_sales,
        "EBIT": ebit,
        "Interest Expense": interest,
        "Operating Cash Flow": ocf,
        "Debt Source": debt_source
    }

    return ratios, accounts, interest_source


# Calculate Apple's financial ratios

apple_ratios, apple_accounts, apple_interest_source = (
    calculate_financial_ratios(
        income_statement,
        balance_sheet,
        cash_flow,
        latest_date,
        model_parameters
    )
)

# Display calculated financial ratios
apple_ratio_table = pd.DataFrame({
    "Financial Ratio": list(apple_ratios.keys()),
    "Value": list(apple_ratios.values())
})

display(apple_ratio_table.round(4))

print("Interest Expense Source:", apple_interest_source)


# ## 7. Financial Health Prediction Engine

def predict_financial_health(ratios, parameters):

    features = parameters["features"]

    # Identify unavailable financial ratios
    missing_features = [
        feature for feature in features
        if not np.isfinite(
            ratios.get(feature, np.nan)
        )
    ]

    # Do not predict with incomplete financial data
    if missing_features:

        return {
            "probability": None,
            "classification": "Unavailable",
            "missing_features": missing_features,
            "contributions": {}
        }

    # Initialize logistic regression score
    score = parameters["intercept"]

    contributions = {}

    # Apply historical model parameters
    for feature in features:

        raw_value = ratios[feature]

        # Step 1: Winsorization
        clipped_value = np.clip(
            raw_value,
            parameters["lower_bounds"][feature],
            parameters["upper_bounds"][feature]
        )

        # Step 2: Standardization
        standardized_value = (
            clipped_value
            - parameters["scaler_mean"][feature]
        ) / parameters["scaler_scale"][feature]

        # Step 3: Regression contribution
        contribution = (
            parameters["coefficients"][feature]
            * standardized_value
        )

        contributions[feature] = float(contribution)

        score += contribution

    # Step 4: Logistic transformation
    probability = float(
        1 / (
            1 + np.exp(-np.clip(score, -700, 700))
        )
    )

    # Step 5: Risk classification
    threshold = parameters[
        "classification_threshold"
    ]

    classification = (
        "High Risk"
        if probability >= threshold
        else "Low Risk"
    )

    return {
        "probability": probability,
        "classification": classification,
        "missing_features": [],
        "contributions": contributions,
        "logistic_score": float(score)
    }


apple_prediction = predict_financial_health(
    apple_ratios,
    model_parameters
)

print("Company: Apple Inc.")
print("Classification:",
      apple_prediction["classification"])

if apple_prediction["probability"] is not None:

    print(
        "Predicted Loss Probability:",
        f"{apple_prediction['probability']:.2%}"
    )

else:

    print("Prediction unavailable.")

    print(
        "Missing Financial Ratios:",
        apple_prediction["missing_features"]
    )


# ## 8. Automated Company Analysis

def analyze_company(ticker_symbol, parameters):

    ticker_symbol = ticker_symbol.strip().upper()

    try:

        # Retrieve company data
        company = yf.Ticker(ticker_symbol)

        info = company.info

        income = company.income_stmt
        balance = company.balance_sheet
        cashflow = company.cashflow

        # Validate financial statements
        if (
            income.empty
            or balance.empty
            or cashflow.empty
        ):

            return {
                "ticker": ticker_symbol,
                "error": "Financial statements unavailable."
            }

        # Restrict the model to supported companies
        country = info.get("country", "Unavailable")
        sector = info.get("sector", "Unavailable")

        if country != "United States":

            return {
                "ticker": ticker_symbol,
                "error": "Outside supported US company universe."
            }

        if sector in [
            "Financial Services",
            "Real Estate",
            "Unavailable"
        ]:

            return {
                "ticker": ticker_symbol,
                "error": "Unsupported or unknown sector."
            }

        if info.get("financialCurrency") != "USD":

            return {
                "ticker": ticker_symbol,
                "error": "Unsupported or unknown reporting currency."
            }

        # Match financial statement dates
        common_dates = sorted(
            set(income.columns)
            & set(balance.columns)
            & set(cashflow.columns),
            reverse=True
        )

        if not common_dates:

            return {
                "ticker": ticker_symbol,
                "error": "No matching fiscal periods."
            }

        # Select the latest fiscal period
        fiscal_date = common_dates[0]

        # Calculate financial ratios
        ratios, accounts, interest_source = (
            calculate_financial_ratios(
                income,
                balance,
                cashflow,
                fiscal_date,
                parameters
            )
        )

        # Generate financial health prediction
        prediction = predict_financial_health(
            ratios,
            parameters
        )

        return {
            "ticker": ticker_symbol,
            "company_name": info.get(
                "longName", ticker_symbol
            ),
            "sector": sector,
            "industry": info.get(
                "industry", "Unavailable"
            ),
            "country": country,
            "fiscal_date": fiscal_date,
            "ratios": ratios,
            "accounts": accounts,
            "interest_source": interest_source,
            "prediction": prediction
        }

    except Exception as e:

        return {
            "ticker": ticker_symbol,
            "error": str(e)
        }


result = analyze_company("MSFT", model_parameters)


result = analyze_company(
    "MSFT",
    model_parameters
)

if "error" in result:

    print(result["error"])

else:

    print("Company:", result["company_name"])
    print("Fiscal Period:", result["fiscal_date"])

    display(
        pd.Series(result["ratios"])
        .to_frame("Financial Ratio")
        .round(4)
    )

    prediction = result["prediction"]

    print(
        "Classification:",
        prediction["classification"]
    )

    if prediction["probability"] is not None:

        print(
            "Predicted Loss Probability:",
            f"{prediction['probability']:.2%}"
        )

    else:

        print(
            "Missing Ratios:",
            prediction["missing_features"]
        )

    print(
        "Interest Expense Source:",
        result["interest_source"]
    )


# ### 8.1. Multi-Company Prediction Testing

# Companies selected for application testing

test_tickers = [
    "AAPL",
    "MSFT",
    "AMZN",
    "NVDA",
    "TSLA",
    "F",
    "RIVN",
    "AAL",
    "DAL",
    "JPM"
]

company_results = {}

testing_results = []

for ticker in test_tickers:

    result = analyze_company(
        ticker,
        model_parameters
    )

    company_results[ticker] = result

    if "error" in result:

        testing_results.append({
            "Ticker": ticker,
            "Fiscal Period": None,
            "Loss Probability (%)": np.nan,
            "Classification": "Unavailable",
            "Missing Ratios": result["error"]
        })

        continue

    prediction = result["prediction"]

    probability = prediction["probability"]

    testing_results.append({
        "Ticker": ticker,

        "Fiscal Period":
            result["fiscal_date"].strftime("%Y-%m-%d"),

        "Loss Probability (%)":
            probability * 100
            if probability is not None
            else np.nan,

        "Classification":
            prediction["classification"],

        "Missing Ratios":
            ", ".join(
                prediction["missing_features"]
            )
    })

# Display results
company_test_table = pd.DataFrame(
    testing_results
)

display(company_test_table.round(2))


# Calculate successful prediction coverage

successful_predictions = (
    company_test_table["Loss Probability (%)"]
    .notna()
    .sum()
)

total_tested = len(company_test_table)

coverage_rate = (
    successful_predictions / total_tested
)

print("Companies Tested:", total_tested)

print(
    "Successful Predictions:",
    successful_predictions
)

print(
    "Overall Prediction Coverage:",
    f"{coverage_rate:.2%}"
)

print("\nClassification Distribution:")

print(
    company_test_table["Classification"]
    .value_counts()
)


# Retain successful company predictions
valid_predictions = company_test_table.dropna(
    subset=["Loss Probability (%)"]
).copy()

valid_predictions = valid_predictions.sort_values(
    "Loss Probability (%)"
)

if not valid_predictions.empty:

    plt.figure(figsize=(10, 6))

    colors = [
        "indianred" if risk == "High Risk"
        else "steelblue"
        for risk in valid_predictions["Classification"]
    ]

    plt.barh(
        valid_predictions["Ticker"],
        valid_predictions["Loss Probability (%)"],
        color=colors
    )

    # Classification threshold
    plt.axvline(
        model_parameters[
            "classification_threshold"
        ] * 100,
        linestyle="--",
        color="black",
        label="35% Risk Threshold"
    )

    plt.xlabel("Predicted Probability of Negative Net Income (%)")

    plt.title("Financial Health Predictor: Company Comparison")

    plt.xlim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.show()

else:

    print("No valid predictions available.")


# ## 9. Financial Data Coverage Improvement
# 
# Alternative financial statement accounts are examined
# to improve prediction coverage while maintaining
# consistency with the historical training methodology.

# Investigate debt accounts for Amazon and Rivian
for ticker in ["AMZN", "RIVN"]:

    company = yf.Ticker(ticker)

    balance = company.balance_sheet

    latest = max(balance.columns)

    debt_accounts = [
        account for account in balance.index
        if "debt" in account.lower()
        or "lease" in account.lower()
    ]

    print(f"\n{ticker}")
    print("Fiscal Period:", latest)

    display(
        (
            balance.loc[debt_accounts, latest]
            / 1_000_000
        ).to_frame("Amount ($ Millions)")
    )


# Test debt availability
debt_test_results = []

for ticker in ["AAPL", "MSFT", "AMZN", "RIVN"]:

    company = yf.Ticker(ticker)

    balance = company.balance_sheet

    if balance.empty:
        continue

    latest = max(balance.columns)

    total_debt, debt_source = extract_total_debt(
        balance,
        latest
    )

    assets = get_financial_value(
        balance,
        "Total Assets",
        latest
    )

    debt_ratio = (
        total_debt / assets
        if np.isfinite(total_debt)
        and np.isfinite(assets)
        and assets > 0
        else np.nan
    )

    debt_test_results.append({
        "Ticker": ticker,
        "Total Debt ($M)": total_debt / 1_000_000,
        "Debt-to-Assets (%)": debt_ratio * 100,
        "Debt Source": debt_source
    })

display(
    pd.DataFrame(debt_test_results).round(2)
)


# Retest companies with previously missing debt data

for ticker in ["AMZN", "RIVN"]:

    result = analyze_company(
        ticker,
        model_parameters
    )

    print(f"\nTicker: {ticker}")

    if "error" in result:

        print(result["error"])
        continue

    prediction = result["prediction"]

    print("Fiscal Period:", result["fiscal_date"])

    print("Debt Source:",
          result["accounts"]["Debt Source"])

    print("Classification:",
          prediction["classification"])

    if prediction["probability"] is not None:

        print(
            "Loss Probability:",
            f"{prediction['probability']:.2%}"
        )

    else:

        print(
            "Missing Ratios:",
            prediction["missing_features"]
        )


# ## 10. Extended Company Prediction Testing

# Additional company testing
additional_tickers = [
    "RIVN",
    "LCID",
    "PLUG",
    "CHPT",
    "JOBY",
    "ACHR",
    "MRNA",
    "ROKU",
    "SNAP",
    "OPEN"
]

extended_results = []

for ticker in additional_tickers:

    result = analyze_company(
        ticker,
        model_parameters
    )

    if "error" in result:

        extended_results.append({
            "Ticker": ticker,
            "Fiscal Period": None,
            "Loss Probability (%)": np.nan,
            "Classification": "Unavailable",
            "Notes": result["error"]
        })

        continue

    prediction = result["prediction"]

    probability = prediction["probability"]

    extended_results.append({
        "Ticker": ticker,

        "Fiscal Period":
            result["fiscal_date"].strftime("%Y-%m-%d"),

        "Loss Probability (%)":
            probability * 100
            if probability is not None
            else np.nan,

        "Classification":
            prediction["classification"],

        "Notes":
            ", ".join(prediction["missing_features"])
    })

extended_test_table = pd.DataFrame(
    extended_results
)

display(
    extended_test_table.sort_values(
        "Loss Probability (%)",
        ascending=False
    ).round(2)
)


# Combine original and extended company testing results
combined_test_table = pd.concat(
    [
        company_test_table,
        extended_test_table
    ],
    ignore_index=True
)

# Remove duplicate company observations
combined_test_table = (
    combined_test_table.drop_duplicates(
        subset="Ticker",
        keep="last"
    )
)

# Retain successful predictions
successful_company_tests = (
    combined_test_table.dropna(
        subset=["Loss Probability (%)"]
    )
    .sort_values("Loss Probability (%)")
)

# Display final comparison table
display(
    successful_company_tests[
        [
            "Ticker",
            "Fiscal Period",
            "Loss Probability (%)",
            "Classification"
        ]
    ].round(2)
)

print("Unique Companies Tested:",
      len(combined_test_table))

print("Successful Predictions:",
      len(successful_company_tests))

print("\nClassification Distribution:")

print(
    combined_test_table["Classification"]
    .value_counts()
)


# Visualize all successful company predictions

if not successful_company_tests.empty:

    plt.figure(figsize=(10, 8))

    colors = [
        "indianred" if risk == "High Risk"
        else "steelblue"
        for risk in successful_company_tests[
            "Classification"
        ]
    ]

    plt.barh(
        successful_company_tests["Ticker"],
        successful_company_tests[
            "Loss Probability (%)"
        ],
        color=colors
    )

    plt.axvline(
        model_parameters[
            "classification_threshold"
        ] * 100,
        color="black",
        linestyle="--",
        label="35% Classification Threshold"
    )

    plt.xlabel(
        "Estimated Next-Year Loss Probability (%)"
    )

    plt.title(
        "Financial Health Predictor: Company Risk Comparison"
    )

    plt.xlim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.show()

else:

    print("No successful predictions available.")
