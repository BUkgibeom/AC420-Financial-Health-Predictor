
import pandas as pd
import numpy as np
import requests
import json
import time
import matplotlib.pyplot as plt

from datetime import datetime, timezone
from google.colab import files

pd.set_option("display.max_columns", None)

print("Libraries imported successfully.")


# %%


# Upload the trained model parameters
uploaded = files.upload()

# Identify the JSON file
json_file = next(
    name for name in uploaded
    if name.endswith(".json")
)

# Load model parameters
with open(json_file, "r") as file:
    model_parameters = json.load(file)

print("Model:", model_parameters["model_name"])

print("Specification:",
      model_parameters["model_specification"])

print("Target:",
      model_parameters["target"])

print("Classification Threshold:",
      model_parameters["classification_threshold"])

print("\nFinancial Ratios:")

for feature in model_parameters["features"]:
    print("-", feature)


# %%


# Configure SEC EDGAR API
headers = {
    "User-Agent": "AC420 Financial Health Predictor YOUR_CONTACT_EMAIL",
    "Accept-Encoding": "gzip, deflate"
}

session = requests.Session()
session.headers.update(headers)


def sec_request(url):

    # Conservative request pacing
    time.sleep(0.5)

    response = session.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


print("SEC EDGAR API configured.")


# %%


# Download SEC company ticker mapping
ticker_url = (
    "https://www.sec.gov/files/"
    "company_tickers.json"
)

ticker_data = sec_request(ticker_url)

ticker_df = pd.DataFrame(
    ticker_data.values()
)

# Convert CIK to the required 10-digit format
ticker_df["cik"] = (
    ticker_df["cik_str"]
    .astype(str)
    .str.zfill(10)
)

ticker_df = ticker_df[
    ["ticker", "title", "cik"]
]

print("Available Company Tickers:",
      len(ticker_df))

display(ticker_df.head(10))


# %%


# Convert ticker into SEC CIK
def get_cik(ticker):

    ticker = ticker.upper().strip()

    matches = ticker_df[
        ticker_df["ticker"] == ticker
    ]

    if matches.empty:
        return None

    return matches.iloc[0]["cik"]


# Test ticker conversion
test_tickers = [
    "NVDA",
    "MSFT",
    "AAPL",
    "AMZN",
    "MRNA",
    "JPM",
    "INVALID123"
]

for ticker in test_tickers:

    print(
        ticker,
        "->",
        get_cik(ticker)
    )


# %%


def get_sec_company_data(ticker):

    cik = get_cik(ticker)

    if cik is None:
        return {
            "error": "Invalid or unsupported ticker."
        }

    # Financial statement data
    facts_url = (
        "https://data.sec.gov/api/xbrl/"
        f"companyfacts/CIK{cik}.json"
    )

    # Company information
    submissions_url = (
        "https://data.sec.gov/submissions/"
        f"CIK{cik}.json"
    )

    try:

        company_facts = sec_request(facts_url)

        company_info = sec_request(
            submissions_url
        )

        return {
            "ticker": ticker.upper().strip(),
            "cik": cik,
            "company_name":
                company_facts.get("entityName"),
            "sic":
                company_info.get("sic"),
            "sic_description":
                company_info.get("sicDescription"),
            "incorporation":
                company_info.get(
                    "stateOfIncorporation"
                ),
            "fiscal_year_end":
                company_info.get("fiscalYearEnd"),
            "facts":
                company_facts.get(
                    "facts", {}
                ).get("us-gaap", {}),
            "retrieved_at":
                datetime.now(
                    timezone.utc
                ).isoformat()
        }

    except Exception as e:

        return {
            "ticker": ticker,
            "error": str(e)
        }


# %%


# Retrieve NVIDIA financial data
nvda_sec = get_sec_company_data("NVDA")

if "error" in nvda_sec:

    print(nvda_sec["error"])

else:

    print("Ticker:",
          nvda_sec["ticker"])

    print("CIK:",
          nvda_sec["cik"])

    print("Company:",
          nvda_sec["company_name"])

    print("SIC:",
          nvda_sec["sic"])

    print("Industry:",
          nvda_sec["sic_description"])

    print("State of Incorporation:",
          nvda_sec["incorporation"])

    print("Fiscal Year End:",
          nvda_sec["fiscal_year_end"])

    print("Available Accounting Fields:",
          len(nvda_sec["facts"]))


# %%


candidate_tags = {
    "Total Assets": [
        "Assets"
    ],

    "Short-Term Debt": [
        "ShortTermBorrowings",
        "ShortTermDebtCurrent",
        "DebtCurrent"
    ],

    "Current Portion of Long-Term Debt": [
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent"
    ],

    "Long-Term Debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
        "LongTermDebt"
    ],

    "Net Income": [
        "NetIncomeLoss",
        "ProfitLoss"
    ],

    "Revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet"
    ],

    "Operating Income": [
        "OperatingIncomeLoss"
    ],

    "Income Before Taxes": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
    ],

    "Interest Expense": [
        "InterestExpense",
        "InterestAndDebtExpense",
        "InterestExpenseNonoperating"
    ],

    "Operating Cash Flow": [
        "NetCashProvidedByUsedInOperatingActivities"
    ]
}

print("Candidate accounting fields defined.")


# %%


# Check available accounting tags
tag_results = []

for account, tags in candidate_tags.items():

    for tag in tags:

        tag_results.append({
            "Financial Account": account,
            "SEC XBRL Tag": tag,
            "Available":
                tag in nvda_sec["facts"]
        })

tag_table = pd.DataFrame(tag_results)

display(tag_table)


# %%


# Examine available annual financial values

available_tags = tag_table.loc[
    tag_table["Available"],
    "SEC XBRL Tag"
].unique()

for tag in available_tags:

    observations = (
        nvda_sec["facts"][tag]
        .get("units", {})
        .get("USD", [])
    )

    annual_records = [
        item for item in observations
        if item.get("form") == "10-K"
    ]

    if not annual_records:
        continue

    annual_df = pd.DataFrame(
        annual_records
    )

    annual_df = annual_df.sort_values(
        ["end", "filed"],
        ascending=False
    )

    annual_df["Value ($M)"] = (
        annual_df["val"] / 1_000_000
    )

    columns = [
        column for column in [
            "start",
            "end",
            "Value ($M)",
            "filed",
            "accn"
        ]
        if column in annual_df.columns
    ]

    print("\nAccounting Tag:", tag)

    display(
        annual_df[columns].head(5)
    )


# %%


def get_annual_records(facts, tag, duration=False):

    observations = (
        facts.get(tag, {})
        .get("units", {})
        .get("USD", [])
    )

    records = []

    for item in observations:

        # Retain annual financial filings
        if item.get("form") not in ["10-K", "10-K/A"]:
            continue

        if "end" not in item or "val" not in item:
            continue

        # Income statement and cash flow accounts
        if duration:

            if "start" not in item:
                continue

            days = (
                pd.Timestamp(item["end"])
                - pd.Timestamp(item["start"])
            ).days

            # Retain full fiscal-year observations
            if not 350 <= days <= 380:
                continue

        # Balance sheet accounts
        else:

            if "start" in item:
                continue

        records.append(item)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])

    return df.sort_values(
        ["end", "filed"],
        ascending=False
    ).reset_index(drop=True)


# %%


def get_sec_value(
    facts,
    tags,
    fiscal_date,
    duration=False,
    accession=None
):

    fiscal_date = pd.Timestamp(fiscal_date)

    for tag in tags:

        records = get_annual_records(
            facts,
            tag,
            duration
        )

        if records.empty:
            continue

        # Match the exact fiscal period
        matches = records[
            records["end"] == fiscal_date
        ]

        # Restrict observations to the selected filing
        if accession is not None:

            matches = matches[
                matches["accn"] == accession
            ]

        if matches.empty:
            continue

        values = matches["val"].dropna().unique()

        # Do not select conflicting observations
        if len(values) != 1:
            continue

        value = float(values[0])

        if np.isfinite(value):

            return value, tag

    return np.nan, "Unavailable"


# %%


def get_sec_fiscal_dates(facts):

    asset_records = get_annual_records(
        facts,
        "Assets",
        duration=False
    )

    if asset_records.empty:
        return []

    fiscal_dates = sorted(
        asset_records["end"].unique(),
        reverse=True
    )

    return [
        pd.Timestamp(date)
        for date in fiscal_dates
    ]


# Test NVIDIA fiscal periods
nvda_dates = get_sec_fiscal_dates(
    nvda_sec["facts"]
)

print("Available NVIDIA Fiscal Periods:")

for date in nvda_dates[:5]:

    print(date.strftime("%Y-%m-%d"))


# %%


def extract_sec_debt(facts, fiscal_date, accession):

    def extract(tags):

        return get_sec_value(
            facts,
            tags,
            fiscal_date,
            accession=accession
        )

    def valid(*values):

        return all(
            np.isfinite(v) and v >= 0
            for v in values
        )

    # Retrieve candidate debt accounts

    combined_debt, combined_tag = extract([
        "DebtLongtermAndShorttermCombinedAmount"
    ])

    current_debt, current_tag = extract([
        "DebtCurrent"
    ])

    noncurrent_debt, noncurrent_tag = extract([
        "LongTermDebtNoncurrent"
    ])

    total_long_debt, total_long_tag = extract([
        "LongTermDebt"
    ])

    short_borrowing, short_tag = extract([
        "ShortTermBorrowings",
        "ShortTermDebtCurrent"
    ])

    current_portion, portion_tag = extract([
        "LongTermDebtCurrent"
    ])

    # Method 1: Reported combined financial debt
    if valid(combined_debt):

        return combined_debt, combined_tag

    # Method 2: Aggregate current and noncurrent debt
    if valid(current_debt, noncurrent_debt):

        return (
            current_debt + noncurrent_debt,
            current_tag + " + " + noncurrent_tag
        )

    # Method 3: Separately reported components
    if valid(
        short_borrowing,
        current_portion,
        noncurrent_debt
    ):

        return (
            short_borrowing
            + current_portion
            + noncurrent_debt,

            short_tag + " + "
            + portion_tag + " + "
            + noncurrent_tag
        )

    # Method 4: Reported long-term debt proxy
    # May exclude separately reported short-term
    # borrowing and lease obligations.
    if valid(total_long_debt):

        return (
            total_long_debt,
            total_long_tag
            + " (Long-term debt proxy)"
        )

    # Method 5: Current and noncurrent long-term debt
    # May exclude other short-term borrowing.
    if valid(current_portion, noncurrent_debt):

        return (
            current_portion + noncurrent_debt,

            portion_tag + " + "
            + noncurrent_tag
            + " (Long-term debt proxy)"
        )

    # Method 6: Insufficient information
    return np.nan, "Unavailable"


# %%


def extract_sec_accounts(facts, fiscal_date):

    fiscal_date = pd.Timestamp(fiscal_date)

    asset_records = get_annual_records(
        facts,
        "Assets"
    )

    if asset_records.empty:
        return {}, {}

    matches = asset_records[
        asset_records["end"] == fiscal_date
    ]

    if matches.empty:
        return {}, {}

    # Select the earliest annual filing
    # containing this fiscal-year-end balance
    filing = matches.sort_values(
        "filed"
    ).iloc[0]

    accession = filing["accn"]

    accounts = {}
    sources = {}

    def extract(account, tags, duration=False):

        value, source = get_sec_value(
            facts,
            tags,
            fiscal_date,
            duration=duration,
            accession=accession
        )

        accounts[account] = value
        sources[account] = source

    # Balance sheet
    extract(
        "Total Assets",
        ["Assets"]
    )

    # Total debt
    debt, debt_source = extract_sec_debt(
        facts,
        fiscal_date,
        accession
    )

    accounts["Total Debt"] = debt
    sources["Total Debt"] = debt_source


    # Net income attributable to the parent
    extract(
        "Net Income",
        ["NetIncomeLoss"],
        duration=True
    )

    # Alternative parent net income calculation
    if not np.isfinite(accounts["Net Income"]):

        profit_loss, profit_tag = get_sec_value(
            facts,
            ["ProfitLoss"],
            fiscal_date,
            duration=True,
            accession=accession
        )

        minority_income, minority_tag = get_sec_value(
            facts,
            ["NetIncomeLossAttributableToNoncontrollingInterest"],
            fiscal_date,
            duration=True,
            accession=accession
        )

        if (
            np.isfinite(profit_loss)
            and np.isfinite(minority_income)
        ):

            accounts["Net Income"] = (
                profit_loss - minority_income
            )

            sources["Net Income"] = (
                profit_tag + " - " + minority_tag
            )


    # Annual revenue
    extract(
        "Revenue",
        [
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "SalesRevenueNet"
        ],
        duration=True
    )


    # Pre-tax income
    extract(
        "Income Before Taxes",
        [
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",

            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
        ],
        duration=True
    )


    # Gross interest expense
    extract(
        "Interest Expense",
        [
            "InterestExpense",
            "InterestExpenseNonoperating",
            "InterestAndDebtExpense"
        ],
        duration=True
    )

    # Operating income for comparison
    extract(
        "Operating Income",
        ["OperatingIncomeLoss"],
        duration=True
    )

    # Operating cash flow
    extract(
        "Operating Cash Flow",
        [
            "NetCashProvidedByUsedInOperatingActivities"
        ],
        duration=True
    )

    # Reconstruct candidate EBIT
    pretax = accounts["Income Before Taxes"]
    interest = accounts["Interest Expense"]

    if (
        np.isfinite(pretax)
        and np.isfinite(interest)
        and interest >= 0
    ):

        accounts["EBIT"] = pretax + interest

        sources["EBIT"] = (
            "Income Before Taxes + Interest Expense"
        )

    else:

        accounts["EBIT"] = np.nan
        sources["EBIT"] = "Unavailable"

    # Identify preceding fiscal year
    fiscal_dates = get_sec_fiscal_dates(facts)

    prior_dates = [
        date for date in fiscal_dates
        if 350 <= (fiscal_date - date).days <= 380
    ]

    prior_revenue = np.nan
    prior_source = "Unavailable"

    if prior_dates:

        prior_date = min(
            prior_dates,
            key=lambda date: abs(
                (fiscal_date - date).days - 365
            )
        )

        # Use prior-year revenue reported in the
        # same annual filing
        prior_revenue, prior_source = get_sec_value(
            facts,
            [
                "Revenues",
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet"
            ],
            prior_date,
            duration=True,
            accession=accession
        )

    accounts["Prior-Year Revenue"] = prior_revenue

    sources["Prior-Year Revenue"] = prior_source

    sources["Filing Accession"] = accession

    sources["Filing Date"] = (
        filing["filed"].strftime("%Y-%m-%d")
    )

    return accounts, sources


# %%


# Select latest fiscal period
latest_sec_date = nvda_dates[0]

# Extract NVIDIA financial accounts
nvda_accounts, nvda_sources = (
    extract_sec_accounts(
        nvda_sec["facts"],
        latest_sec_date
    )
)

# Display financial accounts and sources
nvda_account_table = pd.DataFrame({

    "Financial Account":
        list(nvda_accounts.keys()),

    "Amount ($ Millions)": [
        value / 1_000_000
        for value in nvda_accounts.values()
    ],

    "SEC Source": [
        nvda_sources.get(account)
        for account in nvda_accounts
    ]
})

print(
    "Fiscal Period:",
    latest_sec_date.strftime("%Y-%m-%d")
)

print(
    "Filing Date:",
    nvda_sources.get("Filing Date")
)

display(nvda_account_table.round(2))


# %%


def calculate_sec_ratios(accounts, parameters):

    ratios = {
        feature: np.nan
        for feature in parameters["features"]
    }

    assets = accounts.get(
        "Total Assets", np.nan
    )

    debt = accounts.get(
        "Total Debt", np.nan
    )

    net_income = accounts.get(
        "Net Income", np.nan
    )

    revenue = accounts.get(
        "Revenue", np.nan
    )

    prior_revenue = accounts.get(
        "Prior-Year Revenue", np.nan
    )

    ebit = accounts.get(
        "EBIT", np.nan
    )

    interest = accounts.get(
        "Interest Expense", np.nan
    )

    ocf = accounts.get(
        "Operating Cash Flow", np.nan
    )

    valid_assets = (
        np.isfinite(assets)
        and assets > 0
    )

    # 1. Debt-to-Assets
    if (
        valid_assets
        and np.isfinite(debt)
        and debt >= 0
    ):

        ratios["debt_to_assets"] = debt / assets

    # 2. Return on Assets
    if valid_assets and np.isfinite(net_income):

        ratios["roa"] = net_income / assets

    # 3. Revenue Growth
    if (
        np.isfinite(revenue)
        and np.isfinite(prior_revenue)
        and revenue >= 0
        and prior_revenue > 0
    ):

        ratios["revenue_growth"] = (
            revenue - prior_revenue
        ) / prior_revenue

    # 4. Asset Turnover
    if (
        valid_assets
        and np.isfinite(revenue)
        and revenue >= 0
    ):

        ratios["asset_turnover"] = (
            revenue / assets
        )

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
            ebit / max(
                interest,
                minimum_interest
            )
        )

    # 6. Operating Cash Flow to Assets
    if valid_assets and np.isfinite(ocf):

        ratios["ocf_to_assets"] = ocf / assets

    return ratios


# %%


nvda_ratios = calculate_sec_ratios(
    nvda_accounts,
    model_parameters
)

nvda_ratio_table = pd.DataFrame({

    "Financial Ratio":
        list(nvda_ratios.keys()),

    "Value":
        list(nvda_ratios.values())
})

display(nvda_ratio_table.round(4))


# %%


def predict_financial_health(ratios, parameters):

    features = parameters["features"]

    missing_features = [
        feature
        for feature in features
        if not np.isfinite(
            ratios.get(feature, np.nan)
        )
    ]

    if missing_features:

        return {
            "probability": None,
            "classification": "Unavailable",
            "missing_features": missing_features,
            "contributions": {}
        }

    contributions = {}

    for feature in features:

        raw_value = ratios[feature]

        # Apply training winsorization boundaries
        clipped_value = np.clip(
            raw_value,
            parameters["lower_bounds"][feature],
            parameters["upper_bounds"][feature]
        )

        # Apply training standardization
        standardized_value = (
            clipped_value
            - parameters["scaler_mean"][feature]
        ) / parameters["scaler_scale"][feature]

        # Logistic regression contribution
        contributions[feature] = (
            standardized_value
            * parameters["coefficients"][feature]
        )

    logistic_score = (
        parameters["intercept"]
        + sum(contributions.values())
    )

    # Convert log-odds into probability
    if logistic_score >= 0:

        probability = 1 / (
            1 + np.exp(-logistic_score)
        )

    else:

        exp_score = np.exp(logistic_score)

        probability = exp_score / (
            1 + exp_score
        )

    threshold = parameters[
        "classification_threshold"
    ]

    classification = (
        "High Risk"
        if probability >= threshold
        else "Low Risk"
    )

    return {
        "probability": float(probability),
        "classification": classification,
        "missing_features": [],
        "contributions": contributions,
        "logistic_score": float(logistic_score)
    }


# %%


nvda_prediction = predict_financial_health(
    nvda_ratios,
    model_parameters
)

print("Company:", nvda_sec["company_name"])

print(
    "Fiscal Period:",
    latest_sec_date.strftime("%Y-%m-%d")
)

print("Data Source: SEC EDGAR")

print(
    "Classification:",
    nvda_prediction["classification"]
)

if nvda_prediction["probability"] is not None:

    print(
        "Estimated Next-Year Loss Probability:",
        f"{nvda_prediction['probability']:.4%}"
    )

else:

    print(
        "Missing Financial Ratios:",
        nvda_prediction["missing_features"]
    )


# %%


# Previous Yahoo Finance reference prediction
yahoo_nvda_probability = 0.0056

sec_nvda_probability = nvda_prediction[
    "probability"
]

comparison = pd.DataFrame({

    "Data Source": [
        "Yahoo Finance",
        "SEC EDGAR"
    ],

    "Estimated Loss Probability (%)": [
        yahoo_nvda_probability * 100,

        sec_nvda_probability * 100
        if sec_nvda_probability is not None
        else np.nan
    ],

    "Classification": [
        "Low Risk",
        nvda_prediction["classification"]
    ]
})

display(comparison.round(4))

if sec_nvda_probability is not None:

    difference = abs(
        sec_nvda_probability
        - yahoo_nvda_probability
    ) * 100

    print(
        "Absolute Probability Difference:",
        f"{difference:.4f} percentage points"
    )


# %%


# US states and District of Columbia
us_incorporation_codes = {
    "AL", "AK", "AZ", "AR", "CA",
    "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH",
    "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY",
    "DC"
}


def check_sec_eligibility(company):

    incorporation = company.get(
        "incorporation"
    )

    # US incorporation requirement
    if incorporation not in us_incorporation_codes:

        return (
            False,
            "Outside supported US incorporation universe."
        )

    # SIC classification requirement
    try:

        sic = int(company.get("sic"))

    except (TypeError, ValueError):

        return (
            False,
            "SIC classification unavailable."
        )

    # Exclude financial and real estate companies
    if 6000 <= sic <= 6999:

        return (
            False,
            "Financial and real estate SIC codes are excluded."
        )

    return True, "Eligible"


# %%


def analyze_sec_company(ticker, parameters):

    ticker = ticker.upper().strip()

    # Retrieve SEC company data
    company = get_sec_company_data(ticker)

    if "error" in company:

        return {
            "ticker": ticker,
            "error": company["error"]
        }

    # Check company eligibility
    eligible, message = check_sec_eligibility(
        company
    )

    if not eligible:

        return {
            "ticker": ticker,
            "error": message
        }

    # Identify available annual financial periods
    fiscal_dates = get_sec_fiscal_dates(
        company["facts"]
    )

    if not fiscal_dates:

        return {
            "ticker": ticker,
            "error": "Annual financial statements unavailable."
        }

    # Select most recent fiscal period
    fiscal_date = fiscal_dates[0]

    # Extract financial accounts
    accounts, sources = extract_sec_accounts(
        company["facts"],
        fiscal_date
    )

    # Calculate financial ratios
    ratios = calculate_sec_ratios(
        accounts,
        parameters
    )

    # Generate prediction
    prediction = predict_financial_health(
        ratios,
        parameters
    )

    return {
        "ticker": ticker,
        "company_name": company["company_name"],
        "cik": company["cik"],
        "sic": company["sic"],
        "industry": company["sic_description"],
        "incorporation": company["incorporation"],
        "fiscal_date": fiscal_date.strftime("%Y-%m-%d"),
        "accounts": accounts,
        "sources": sources,
        "ratios": ratios,
        "prediction": prediction,
        "data_source": "SEC EDGAR",
        "retrieved_at": company["retrieved_at"]
    }


# %%


msft_sec = analyze_sec_company(
    "MSFT",
    model_parameters
)

if "error" in msft_sec:

    print(msft_sec["error"])

else:

    print("Company:", msft_sec["company_name"])

    print("Fiscal Period:",
          msft_sec["fiscal_date"])

    print("SIC:", msft_sec["sic"])

    print("Classification:",
          msft_sec["prediction"]["classification"])

    probability = msft_sec["prediction"]["probability"]

    if probability is not None:

        print(
            "Estimated Loss Probability:",
            f"{probability:.4%}"
        )

    else:

        print(
            "Missing Ratios:",
            msft_sec["prediction"]["missing_features"]
        )

    display(
        pd.DataFrame({
            "Financial Ratio":
                list(msft_sec["ratios"].keys()),

            "Value":
                list(msft_sec["ratios"].values())
        }).round(4)
    )


# %%


sec_test_tickers = [
    "NVDA",
    "MSFT",
    "AAPL",
    "AMZN",
    "TSLA",
    "F",
    "RIVN",
    "AAL",
    "DAL",
    "JPM",
    "LCID",
    "PLUG",
    "CHPT",
    "JOBY",
    "ACHR",
    "MRNA",
    "ROKU",
    "SNAP",
    "OPEN",
    "INVALID123"
]

print("Companies and test tickers:",
      len(sec_test_tickers))


# %%


sec_company_results = {}

sec_test_results = []

for ticker in sec_test_tickers:

    print("Analyzing:", ticker)

    try:

        result = analyze_sec_company(
            ticker,
            model_parameters
        )

    except Exception as e:

        result = {
            "ticker": ticker,
            "error": str(e)
        }

    sec_company_results[ticker] = result

    if "error" in result:

        sec_test_results.append({

            "Ticker": ticker,

            "Fiscal Period": None,

            "Loss Probability (%)": np.nan,

            "Classification": "Unavailable",

            "Missing Ratios": "",

            "Notes": result["error"]
        })

        continue

    prediction = result["prediction"]

    probability = prediction["probability"]

    sec_test_results.append({

        "Ticker": ticker,

        "Fiscal Period":
            result["fiscal_date"],

        "Loss Probability (%)":
            probability * 100
            if probability is not None
            else np.nan,

        "Classification":
            prediction["classification"],

        "Missing Ratios":
            ", ".join(
                prediction["missing_features"]
            ),

        "Notes": ""
    })


sec_test_table = pd.DataFrame(
    sec_test_results
)

display(
    sec_test_table.round(4)
)


# %%


# Exclude the deliberately invalid ticker
coverage_table = sec_test_table[
    sec_test_table["Ticker"] != "INVALID123"
].copy()

successful_sec_tests = (
    coverage_table.dropna(
        subset=["Loss Probability (%)"]
    )
)

print(
    "Companies Tested:",
    len(coverage_table)
)

print(
    "Successful Predictions:",
    len(successful_sec_tests)
)

print(
    "Prediction Coverage:",
    f"{len(successful_sec_tests) / len(coverage_table):.2%}"
)

print("\nClassification Distribution:")

print(
    coverage_table["Classification"]
    .value_counts()
)

print("\nUnavailable Predictions:")

display(
    coverage_table[
        coverage_table["Classification"] == "Unavailable"
    ]
)


# %%


# Reference predictions from the completed
# Yahoo Finance integration notebook.
# Values are rounded to two decimal places.

yahoo_reference = {
    "NVDA": 0.56,
    "MSFT": 10.51,
    "AMZN": 15.64,
    "ROKU": 24.76,
    "TSLA": 25.57,
    "DAL": 26.25,
    "AAL": 33.30,
    "SNAP": 33.77,
    "F": 34.58,
    "RIVN": 55.49,
    "CHPT": 57.37,
    "PLUG": 81.44,
    "LCID": 84.57,
    "MRNA": 94.30
}

yahoo_reference_table = pd.DataFrame({

    "Ticker":
        list(yahoo_reference.keys()),

    "Yahoo Probability (%)":
        list(yahoo_reference.values())
})

threshold_pct = (
    model_parameters["classification_threshold"]
    * 100
)

yahoo_reference_table["Yahoo Classification"] = (
    np.where(
        yahoo_reference_table["Yahoo Probability (%)"]
        >= threshold_pct,
        "High Risk",
        "Low Risk"
    )
)

display(yahoo_reference_table)


# %%


# Prepare SEC prediction table
sec_comparison_table = sec_test_table[
    [
        "Ticker",
        "Fiscal Period",
        "Loss Probability (%)",
        "Classification"
    ]
].rename(columns={

    "Loss Probability (%)":
        "SEC Probability (%)",

    "Classification":
        "SEC Classification"
})

# Merge the two data sources
source_comparison = pd.merge(

    yahoo_reference_table,

    sec_comparison_table,

    on="Ticker",

    how="outer"
)

# Calculate probability differences
source_comparison["Difference (pp)"] = (

    source_comparison["SEC Probability (%)"]

    - source_comparison["Yahoo Probability (%)"]
)

# Only compare companies with both predictions
valid_comparison = (
    source_comparison.dropna(
        subset=[
            "Yahoo Probability (%)",
            "SEC Probability (%)"
        ]
    ).copy()
)

valid_comparison["Classification Match"] = (

    valid_comparison["Yahoo Classification"]

    == valid_comparison["SEC Classification"]
)

display(
    valid_comparison.round(4)
)


# %%


if not valid_comparison.empty:

    mean_difference = (
        valid_comparison["Difference (pp)"]
        .abs()
        .mean()
    )

    maximum_difference = (
        valid_comparison["Difference (pp)"]
        .abs()
        .max()
    )

    classification_agreement = (
        valid_comparison["Classification Match"]
        .mean()
    )

    print(
        "Companies with Both Predictions:",
        len(valid_comparison)
    )

    print(
        "Mean Absolute Probability Difference:",
        f"{mean_difference:.4f} percentage points"
    )

    print(
        "Maximum Absolute Probability Difference:",
        f"{maximum_difference:.4f} percentage points"
    )

    print(
        "Classification Agreement:",
        f"{classification_agreement:.2%}"
    )

else:

    print("No comparable predictions available.")


# %%


if not valid_comparison.empty:

    plot_data = valid_comparison.sort_values(
        "Yahoo Probability (%)"
    )

    x = np.arange(len(plot_data))

    width = 0.38

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    ax.bar(
        x - width / 2,
        plot_data["Yahoo Probability (%)"],
        width,
        label="Yahoo Finance",
        color="steelblue"
    )

    ax.bar(
        x + width / 2,
        plot_data["SEC Probability (%)"],
        width,
        label="SEC EDGAR",
        color="darkorange"
    )

    ax.axhline(
        threshold_pct,
        color="black",
        linestyle="--",
        label="Classification Threshold"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        plot_data["Ticker"]
    )

    ax.set_ylabel(
        "Estimated Next-Year Loss Probability (%)"
    )

    ax.set_title(
        "Financial Health Prediction: "
        "Yahoo Finance vs. SEC EDGAR"
    )

    ax.set_ylim(0, 100)

    ax.legend()

    plt.tight_layout()

    plt.show()


# %%


missing_account_results = []

required_accounts = [
    "Total Assets",
    "Total Debt",
    "Net Income",
    "Revenue",
    "Prior-Year Revenue",
    "EBIT",
    "Interest Expense",
    "Operating Cash Flow"
]

for ticker, result in sec_company_results.items():

    if "error" in result:
        continue

    accounts = result["accounts"]

    for account in required_accounts:

        value = accounts.get(
            account,
            np.nan
        )

        if not np.isfinite(value):

            missing_account_results.append({

                "Ticker": ticker,

                "Fiscal Period":
                    result["fiscal_date"],

                "Missing Account": account
            })

missing_account_table = pd.DataFrame(
    missing_account_results,
    columns=[
        "Ticker",
        "Fiscal Period",
        "Missing Account"
    ]
)

display(missing_account_table)


# %%


if not missing_account_table.empty:

    missing_summary = (
        missing_account_table["Missing Account"]
        .value_counts()
        .rename_axis("Financial Account")
        .reset_index(name="Companies Missing Data")
    )

    display(missing_summary)

    plt.figure(figsize=(9, 5))

    plt.barh(
        missing_summary["Financial Account"],
        missing_summary["Companies Missing Data"],
        color="indianred"
    )

    plt.xlabel("Number of Companies")

    plt.title(
        "SEC Financial Data Availability"
    )

    plt.tight_layout()

    plt.show()

else:

    print(
        "No missing required financial accounts "
        "among retrieved companies."
    )


# %%


# Store retrieved company data for further analysis
sec_diagnostic_data = {}

diagnostic_tickers = [
    "MSFT",
    "AAPL",
    "AMZN",
    "TSLA",
    "F",
    "RIVN",
    "AAL",
    "DAL",
    "LCID",
    "PLUG",
    "CHPT",
    "JOBY",
    "MRNA",
    "SNAP"
]

for ticker in diagnostic_tickers:

    print("Retrieving:", ticker)

    sec_diagnostic_data[ticker] = (
        get_sec_company_data(ticker)
    )

print("\nCompany data retrieval completed.")


# %%


debt_diagnostic_results = []

for ticker, company in sec_diagnostic_data.items():

    if "error" in company:
        continue

    facts = company["facts"]

    fiscal_dates = get_sec_fiscal_dates(facts)

    if not fiscal_dates:
        continue

    fiscal_date = fiscal_dates[0]

    accounts, sources = extract_sec_accounts(
        facts,
        fiscal_date
    )

    accession = sources.get("Filing Accession")

    if accession is None:
        continue

    # Identify potentially relevant debt tags
    debt_tags = [
        tag for tag in facts
        if "debt" in tag.lower()
        or "borrow" in tag.lower()
        or "leaseobligation" in tag.lower()
        or "leaseliability" in tag.lower()
    ]

    for tag in debt_tags:

        value, source = get_sec_value(
            facts,
            [tag],
            fiscal_date,
            duration=False,
            accession=accession
        )

        if np.isfinite(value):

            debt_diagnostic_results.append({

                "Ticker": ticker,

                "Fiscal Period":
                    fiscal_date.strftime("%Y-%m-%d"),

                "Accounting Tag": tag,

                "Description":
                    facts[tag].get("description", ""),

                "Amount ($M)":
                    value / 1_000_000
            })


debt_diagnostic_table = pd.DataFrame(
    debt_diagnostic_results
)

display(
    debt_diagnostic_table.round(2)
)


# %%


display(
    debt_diagnostic_table[
        debt_diagnostic_table["Ticker"] == "MSFT"
    ].round(2)
)


# %%


income_diagnostic_results = []

income_diagnostic_tickers = [
    "AAPL",
    "AMZN",
    "DAL",
    "JOBY",
    "MRNA",
    "F"
]

for ticker in income_diagnostic_tickers:

    company = sec_diagnostic_data.get(ticker, {})

    if "error" in company or "facts" not in company:
        continue

    facts = company["facts"]

    fiscal_dates = get_sec_fiscal_dates(facts)

    if not fiscal_dates:
        continue

    fiscal_date = fiscal_dates[0]

    accounts, sources = extract_sec_accounts(
        facts,
        fiscal_date
    )

    accession = sources.get("Filing Accession")

    if accession is None:
        continue

    relevant_tags = [

        tag for tag in facts

        if "interestexpense" in tag.lower()

        or "interestanddebt" in tag.lower()

        or "incometax" in tag.lower()

        or "beforetax" in tag.lower()

        or "pretax" in tag.lower()

        or "netincome" in tag.lower()

        or "profitloss" in tag.lower()

        or "operatingincomeloss" in tag.lower()
    ]

    for tag in relevant_tags:

        value, source = get_sec_value(
            facts,
            [tag],
            fiscal_date,
            duration=True,
            accession=accession
        )

        if np.isfinite(value):

            income_diagnostic_results.append({

                "Ticker": ticker,

                "Fiscal Period":
                    fiscal_date.strftime("%Y-%m-%d"),

                "Accounting Tag": tag,

                "Description":
                    facts[tag].get("description", ""),

                "Amount ($M)":
                    value / 1_000_000
            })


income_diagnostic_table = pd.DataFrame(
    income_diagnostic_results
)

display(
    income_diagnostic_table.round(2)
)


# %%


display(
    income_diagnostic_table[
        income_diagnostic_table["Ticker"] == "MRNA"
    ].round(2)
)


# %%


display(
    income_diagnostic_table[
        income_diagnostic_table["Ticker"].isin(
            ["AMZN", "F"]
        )
    ].round(2)
)


# %%


eligibility_diagnostics = []

for ticker in ["ACHR", "OPEN", "ROKU", "JPM"]:

    company = get_sec_company_data(ticker)

    eligibility_diagnostics.append({

        "Ticker": ticker,

        "CIK": get_cik(ticker),

        "Company":
            company.get("company_name"),

        "Incorporation":
            company.get("incorporation"),

        "SIC":
            company.get("sic"),

        "Industry":
            company.get("sic_description"),

        "Error":
            company.get("error")
    })

display(
    pd.DataFrame(eligibility_diagnostics)
)


# %%


# Export accounting diagnostic results

debt_diagnostic_table.to_csv(
    "sec_debt_diagnostics.csv",
    index=False
)

income_diagnostic_table.to_csv(
    "sec_income_diagnostics.csv",
    index=False
)

print("Diagnostic files created successfully.")

files.download(
    "sec_debt_diagnostics.csv"
)

files.download(
    "sec_income_diagnostics.csv"
)


# %%


# Final SEC company prediction summary

final_sec_table = sec_test_table[
    sec_test_table["Ticker"] != "INVALID123"
].copy()

final_successful = final_sec_table.dropna(
    subset=["Loss Probability (%)"]
)

print("Companies Tested:",
      len(final_sec_table))

print("Successful Predictions:",
      len(final_successful))

print(
    "Prediction Coverage:",
    f"{len(final_successful) / len(final_sec_table):.2%}"
)

print("\nClassification Distribution:")

print(
    final_sec_table["Classification"]
    .value_counts()
)

display(
    final_sec_table.sort_values(
        "Loss Probability (%)",
        ascending=False
    ).round(4)
)

# Identify companies using debt proxies
proxy_results = []

for ticker, result in sec_company_results.items():

    if "error" in result:
        continue

    debt_source = result["sources"].get(
        "Total Debt",
        "Unavailable"
    )

    proxy_results.append({
        "Ticker": ticker,
        "Debt Source": debt_source,
        "Debt Proxy Used": "proxy" in debt_source.lower(),
        "Classification":
            result["prediction"]["classification"]
    })

debt_source_table = pd.DataFrame(proxy_results)

print("\nDebt Extraction Methods:")

display(debt_source_table)


# %%


# Additional companies for SEC financial data coverage

additional_sec_tickers = [

    # Technology
    "AMD", "INTC", "ORCL", "IBM",
    "CSCO", "QCOM", "AVGO", "TXN",
    "ADBE", "CRM", "MU", "AMAT",

    # Communication Services
    "META", "GOOGL", "NFLX",
    "DIS", "CMCSA",

    # Consumer Discretionary
    "GM", "NKE", "SBUX",
    "HD", "LOW", "MCD",

    # Consumer Staples
    "KO", "PEP", "WMT",
    "COST", "PG", "MDLZ",

    # Healthcare
    "PFE", "JNJ", "ABBV",
    "LLY", "BMY", "GILD",

    # Energy
    "XOM", "CVX", "COP",
    "OXY", "SLB",

    # Industrials
    "CAT", "BA", "GE",
    "UPS", "FDX", "HON",

    # Airlines
    "UAL", "LUV",

    # Emerging Growth
    "NIO", "BE"
]

print(
    "Additional Companies:",
    len(additional_sec_tickers)
)


# %%


# Preserve the original company analysis results
expanded_sec_results = {
    ticker: result
    for ticker, result in sec_company_results.items()
    if ticker != "INVALID123"
}

# Preserve company facts for historical analysis
expanded_company_data = dict(sec_diagnostic_data)

expanded_company_data["NVDA"] = nvda_sec

# Retrieve and analyze additional companies
for ticker in additional_sec_tickers:

    print("Analyzing:", ticker)

    try:

        company = get_sec_company_data(ticker)

        expanded_company_data[ticker] = company

        if "error" in company:

            expanded_sec_results[ticker] = {
                "ticker": ticker,
                "error": company["error"]
            }

            continue

        eligible, message = check_sec_eligibility(
            company
        )

        if not eligible:

            expanded_sec_results[ticker] = {
                "ticker": ticker,
                "error": message
            }

            continue

        fiscal_dates = get_sec_fiscal_dates(
            company["facts"]
        )

        if not fiscal_dates:

            expanded_sec_results[ticker] = {
                "ticker": ticker,
                "error": "Annual financial data unavailable."
            }

            continue

        fiscal_date = fiscal_dates[0]

        accounts, sources = extract_sec_accounts(
            company["facts"],
            fiscal_date
        )

        ratios = calculate_sec_ratios(
            accounts,
            model_parameters
        )

        prediction = predict_financial_health(
            ratios,
            model_parameters
        )

        expanded_sec_results[ticker] = {

            "ticker": ticker,

            "company_name":
                company["company_name"],

            "cik": company["cik"],

            "sic": company["sic"],

            "industry":
                company["sic_description"],

            "incorporation":
                company["incorporation"],

            "fiscal_date":
                fiscal_date.strftime("%Y-%m-%d"),

            "accounts": accounts,

            "sources": sources,

            "ratios": ratios,

            "prediction": prediction,

            "data_source": "SEC EDGAR",

            "retrieved_at":
                company["retrieved_at"]
        }

    except Exception as e:

        expanded_sec_results[ticker] = {
            "ticker": ticker,
            "error": str(e)
        }

print("\nExpanded company testing completed.")


# %%


expanded_summary = []

for ticker, result in expanded_sec_results.items():

    if "error" in result:

        expanded_summary.append({

            "Ticker": ticker,

            "Company": None,

            "Fiscal Period": None,

            "Loss Probability (%)": np.nan,

            "Classification": "Unavailable",

            "Debt Proxy Used": None,

            "Notes": result["error"]
        })

        continue

    prediction = result["prediction"]

    probability = prediction["probability"]

    debt_source = result["sources"].get(
        "Total Debt",
        "Unavailable"
    )

    expanded_summary.append({

        "Ticker": ticker,

        "Company": result["company_name"],

        "Fiscal Period": result["fiscal_date"],

        "Loss Probability (%)":
            probability * 100
            if probability is not None
            else np.nan,

        "Classification":
            prediction["classification"],

        "Debt Proxy Used":
            "proxy" in debt_source.lower(),

        "Notes":
            ", ".join(
                prediction["missing_features"]
            )
    })

expanded_sec_table = pd.DataFrame(
    expanded_summary
)

supported_companies = (
    expanded_sec_table.dropna(
        subset=["Loss Probability (%)"]
    )
    .sort_values("Loss Probability (%)")
)

print(
    "Total Companies Tested:",
    len(expanded_sec_table)
)

print(
    "Supported Companies:",
    len(supported_companies)
)

print(
    "Prediction Coverage:",
    f"{len(supported_companies) / len(expanded_sec_table):.2%}"
)

print("\nClassification Distribution:")

print(
    expanded_sec_table["Classification"]
    .value_counts()
)

display(supported_companies.round(4))


# %%


if not supported_companies.empty:

    plot_data = supported_companies.sort_values(
        "Loss Probability (%)"
    )

    colors = [

        "indianred"
        if risk == "High Risk"
        else "steelblue"

        for risk in plot_data["Classification"]
    ]

    plt.figure(
        figsize=(
            11,
            max(6, len(plot_data) * 0.35)
        )
    )

    plt.barh(
        plot_data["Ticker"],
        plot_data["Loss Probability (%)"],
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
        "SEC EDGAR Financial Health Predictions"
    )

    plt.xlim(0, 100)

    plt.legend()

    plt.tight_layout()

    plt.show()


# %%


def extract_sec_history(
    company,
    parameters,
    number_of_years=5
):

    if "error" in company:
        return []

    fiscal_dates = get_sec_fiscal_dates(
        company["facts"]
    )

    historical_results = []

    for fiscal_date in fiscal_dates[:number_of_years]:

        accounts, sources = extract_sec_accounts(
            company["facts"],
            fiscal_date
        )

        if not accounts:
            continue

        ratios = calculate_sec_ratios(
            accounts,
            parameters
        )

        prediction = predict_financial_health(
            ratios,
            parameters
        )

        historical_results.append({

            "fiscal_date":
                fiscal_date.strftime("%Y-%m-%d"),

            "accounts": accounts,

            "sources": sources,

            "ratios": ratios,

            "prediction": prediction
        })

    return historical_results


# %%


nvda_history = extract_sec_history(
    nvda_sec,
    model_parameters,
    number_of_years=5
)

nvda_history_table = pd.DataFrame([

    {
        "Fiscal Period": row["fiscal_date"],

        **row["ratios"],

        "Loss Probability (%)":
            row["prediction"]["probability"] * 100
            if row["prediction"]["probability"] is not None
            else np.nan,

        "Classification":
            row["prediction"]["classification"]
    }

    for row in nvda_history
])

display(nvda_history_table.round(4))


# %%


supported_tickers = (
    supported_companies["Ticker"].tolist()
)

sec_historical_database = {}

for ticker in supported_tickers:

    print("Extracting historical data:", ticker)

    try:

        company = expanded_company_data.get(
            ticker
        )

        # Retrieve company facts only when
        # they are not already in memory
        if company is None or "error" in company:

            company = get_sec_company_data(ticker)

            expanded_company_data[ticker] = company

        sec_historical_database[ticker] = (
            extract_sec_history(
                company,
                model_parameters,
                number_of_years=5
            )
        )

    except Exception as e:

        print("Historical extraction error:", str(e))

        sec_historical_database[ticker] = []

print("\nHistorical data extraction completed.")

print(
    "Companies:",
    len(sec_historical_database)
)

print(
    "Total Annual Observations:",
    sum(
        len(history)
        for history in sec_historical_database.values()
    )
)


# %%


company_database = {

    "data_source": "SEC EDGAR",

    "exported_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model_name":
        model_parameters["model_name"],

    "model_specification":
        model_parameters["model_specification"],

    "supported_company_count":
        len(supported_tickers),

    "companies": {},

    "unavailable_companies": {}
}

for ticker in supported_tickers:

    result = expanded_sec_results[ticker]

    debt_source = result["sources"].get(
        "Total Debt",
        "Unavailable"
    )

    history = sec_historical_database.get(
        ticker, []
    )

    # Store accounting inputs rather than
    # hardcoded prediction probabilities

    historical_accounts = [

        {
            "fiscal_date": row["fiscal_date"],

            "accounts": row["accounts"],

            "sources": row["sources"]
        }

        for row in history
    ]

    company_database["companies"][ticker] = {

        "ticker": ticker,

        "company_name":
            result["company_name"],

        "cik": result["cik"],

        "sic": result["sic"],

        "industry": result["industry"],

        "incorporation":
            result["incorporation"],

        "fiscal_date":
            result["fiscal_date"],

        "retrieved_at":
            result["retrieved_at"],

        "accounts":
            result["accounts"],

        "sources":
            result["sources"],

        "debt_proxy_used":
            "proxy" in debt_source.lower(),

        "history": historical_accounts
    }

# Record why other tested companies
# could not be supported

for ticker, result in expanded_sec_results.items():

    if ticker in supported_tickers:
        continue

    if "error" in result:

        reason = result["error"]

    else:

        reason = "Missing ratios: " + ", ".join(
            result["prediction"]["missing_features"]
        )

    company_database["unavailable_companies"][
        ticker
    ] = reason

print("Financial database created.")

print(
    "Supported Companies:",
    len(company_database["companies"])
)

print(
    "Unavailable Companies:",
    len(company_database["unavailable_companies"])
)


# %%


def make_json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, (bool, np.bool_)):

        return bool(value)

    if isinstance(value, (np.integer, int)):

        return int(value)

    if isinstance(value, (np.floating, float)):

        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, pd.Timestamp):

        return value.isoformat()

    return value


safe_company_database = make_json_safe(
    company_database
)

print("JSON serialization preparation completed.")


# %%


with open(
    "company_financial_data.json",
    "w"
) as file:

    json.dump(
        safe_company_database,
        file,
        indent=4,
        allow_nan=False
    )

print(
    "company_financial_data.json "
    "exported successfully."
)


# %%


with open(
    "company_financial_data.json",
    "r"
) as file:

    loaded_company_database = json.load(file)

print(
    "Data Source:",
    loaded_company_database["data_source"]
)

print(
    "Supported Companies:",
    len(loaded_company_database["companies"])
)

print(
    "Export Date:",
    loaded_company_database["exported_at"]
)


# %%


verification_results = []

for ticker, company in (
    loaded_company_database["companies"].items()
):

    # Convert JSON null values back to NaN
    accounts = {

        account:
            np.nan if value is None else value

        for account, value
        in company["accounts"].items()
    }

    # Recalculate financial ratios
    ratios = calculate_sec_ratios(
        accounts,
        model_parameters
    )

    # Recalculate model prediction
    prediction = predict_financial_health(
        ratios,
        model_parameters
    )

    exported_probability = prediction["probability"]

    original_probability = (
        expanded_sec_results[ticker]
        ["prediction"]["probability"]
    )

    difference = (

        abs(
            exported_probability
            - original_probability
        )

        if exported_probability is not None
        and original_probability is not None

        else np.nan
    )

    verification_results.append({

        "Ticker": ticker,

        "Original Probability":
            original_probability,

        "Exported Probability":
            exported_probability,

        "Absolute Difference":
            difference,

        "Classification Match":

            prediction["classification"]

            == expanded_sec_results[ticker]
            ["prediction"]["classification"]
    })

verification_table = pd.DataFrame(
    verification_results
)

display(verification_table.round(10))

if (
    not verification_table.empty

    and verification_table[
        "Absolute Difference"
    ].notna().all()

    and (
        verification_table[
            "Absolute Difference"
        ] < 1e-10
    ).all()

    and verification_table[
        "Classification Match"
    ].all()
):

    print(
        "\nSUCCESS: All exported company "
        "predictions match the original predictions."
    )

else:

    print(
        "\nWARNING: Prediction differences "
        "require investigation."
    )


# %%


files.download(
    "company_financial_data.json"
)
