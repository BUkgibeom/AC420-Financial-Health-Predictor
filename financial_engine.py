import numpy as np
import pandas as pd
import yfinance as yf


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



# Retrieve the first valid value from candidate accounts

def get_first_available(statement, accounts, date):

    for account in accounts:

        value = get_financial_value(
            statement, account, date
        )

        if np.isfinite(value):

            return value, account

    return np.nan, "Unavailable"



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

    # 1. Debt-to-Assets (Updated)
    total_debt, debt_source = extract_total_debt(
        balance_sheet,
        fiscal_date
    )

    if valid_assets and np.isfinite(total_debt):

        ratios["debt_to_assets"] = (
            total_debt / assets
        )

    # 2. Return on Assets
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



def analyze_company(ticker_symbol, parameters):

    ticker_symbol = ticker_symbol.strip().upper()

    try:

        # Retrieve company data
        company = yf.Ticker(ticker_symbol)

        info = company.get_info() or {}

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
        country = str(info.get("country") or "").strip()
        sector = str(info.get("sector") or "").strip()
        currency = str(info.get("financialCurrency") or "").strip().upper()

        missing = [key for key, value in [("country", country), ("sector", sector), ("financialCurrency", currency)] if not value or value.lower() in ("unavailable", "unknown", "none", "nan")]
        if missing:
            return {"ticker": ticker_symbol, "error": "Yahoo Finance company metadata unavailable: " + ", ".join(missing) + ". yfinance version: " + yf.__version__ + ". Please retry later."}

        if country.casefold() not in {"united states", "united states of america", "us", "usa"}:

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

        if currency != "USD":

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
            "prediction": prediction,
            "history": historical_ratios(income, balance, cashflow, common_dates, parameters)
        }

    except Exception as e:

        return {
            "ticker": ticker_symbol,
            "error": str(e)
        }


def historical_ratios(income, balance, cashflow, dates, parameters):
    rows = []
    for date in dates:
        ratios, _, _ = calculate_financial_ratios(income, balance, cashflow, date, parameters)
        pred = predict_financial_health(ratios, parameters)
        rows.append({"Fiscal period": date, **ratios, "Loss probability": pred["probability"]})
    return pd.DataFrame(rows).sort_values("Fiscal period")
