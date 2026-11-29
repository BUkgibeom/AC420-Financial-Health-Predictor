"""Offline SEC snapshot inference. No network requests."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATABASE = json.loads((ROOT / "company_financial_data.json").read_text())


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


def analyze_company(ticker, parameters):
    ticker = ticker.strip().upper()
    company = DATABASE["companies"].get(ticker)
    if company is None:
        return {"ticker": ticker, "error": DATABASE["unavailable_companies"].get(ticker, "Ticker is not in this curated SEC snapshot.")}
    def clean(accounts):
        return {k: np.nan if v is None else v for k,v in accounts.items()}
    accounts = clean(company["accounts"])
    ratios = calculate_sec_ratios(accounts, parameters)
    prediction = predict_financial_health(ratios, parameters)
    history = []
    for row in company["history"]:
        r = calculate_sec_ratios(clean(row["accounts"]), parameters)
        pred = predict_financial_health(r, parameters)
        history.append({"Fiscal period": pd.Timestamp(row["fiscal_date"]), **r,
                        "Loss probability": pred["probability"],
                        "Debt source": row["sources"].get("Total Debt", "Unavailable")})
    return {**company, "fiscal_date": pd.Timestamp(company["fiscal_date"]),
            "accounts": {**accounts, "Debt Source": company["sources"]["Total Debt"]},
            "ratios": ratios, "prediction": prediction,
            "interest_source": company["sources"]["Interest Expense"],
            "history": pd.DataFrame(history).sort_values("Fiscal period"),
            "sector": "SEC SIC " + str(company["sic"])}
