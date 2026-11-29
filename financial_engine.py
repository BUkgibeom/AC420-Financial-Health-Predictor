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
