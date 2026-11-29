import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from financial_engine import analyze_company, predict_financial_health, DATABASE

ROOT = Path(__file__).resolve().parent
with (ROOT / 'model_parameters.json').open() as f:
    params = json.load(f)
FEATURES = params['features']
LABELS = dict(zip(FEATURES, ['Debt-to-Assets','Return on Assets','Revenue Growth','Asset Turnover','Adjusted Interest Coverage','Operating Cash Flow to Assets']))
MULTIPLES = {'asset_turnover','interest_coverage'}
THRESHOLD = params['classification_threshold']

def fmt(k,v):
    return 'Unavailable' if not np.isfinite(v) else (f'{v:.2f}x' if k in MULTIPLES else f'{v:.2%}')

@st.cache_data(ttl=1800, show_spinner=False)
def fetch(ticker):
    return analyze_company(ticker, params)

st.set_page_config(page_title='Financial Health Predictor', layout='wide')
st.title('Financial Health Predictor')
st.caption('AC420 • Boston University Questrom School of Business • GiBeom Kim and Myungjun Park')
st.caption(f"SEC EDGAR snapshot exported {DATABASE['exported_at'][:10]} • {len(DATABASE['companies'])} supported companies • No live data requests")
with st.expander("Unavailable tested companies"):
    st.dataframe(pd.DataFrame([{"Ticker": t, "Reason": v} for t,v in DATABASE["unavailable_companies"].items()]), hide_index=True)
st.write('Estimate the probability of negative net income in the following fiscal year for supported U.S. non-financial companies.')
with st.form('company'):
    options = sorted(DATABASE["companies"])
    ticker = st.selectbox("Supported stock ticker", options, index=options.index("MSFT"))
    submitted = st.form_submit_button('Analyze company')
if submitted or 'selected_ticker' not in st.session_state:
    st.session_state.selected_ticker = ticker
selected = st.session_state.selected_ticker
with st.spinner('Calculating from stored SEC annual statements…'):
    result = fetch(selected) if selected else {'error':'Enter a ticker.'}

tabs = st.tabs(['Overview','Financial ratios','Historical trends','Peer comparison','What-if analysis','Model performance','Concepts & Help','Source Code','Data Sources'])
valid = 'error' not in result
if valid:
    ratios = result['ratios']
    pred = result['prediction']
    fiscal = result['fiscal_date'].strftime('%Y-%m-%d')
else:
    st.warning(f"{selected}: {result['error']}")

with tabs[0]:
    if valid:
        st.subheader(f"{result['company_name']} ({selected})")
        st.caption(f"{result['sector']} • {result['industry']} • Annual statements ending {fiscal}")
        if pred['probability'] is None:
            st.warning('Prediction unavailable: ' + ', '.join(LABELS[k] for k in pred['missing_features']))
        else:
            a,b,c = st.columns(3)
            a.metric('Estimated next-year loss probability', f"{pred['probability']:.2%}")
            b.metric('Classification', pred['classification'])
            c.metric('Risk threshold', f'{THRESHOLD:.0%}')
            st.progress(pred['probability'])
        st.caption('A high-risk label refers to next-year accounting losses, not bankruptcy or default. Estimates are not guarantees.')
        st.write('Debt source:', result['accounts']['Debt Source'])
        st.write('Interest expense source:', result['interest_source'])
        st.caption(f"Filing date: {result['sources']['Filing Date']} | Retrieved: {result['retrieved_at'][:10]}")
        filing_url = f"https://www.sec.gov/Archives/edgar/data/{int(result['cik'])}/{result['sources']['Filing Accession'].replace('-', '')}/"
        st.markdown(f"[SEC filing directory]({filing_url})")
        if result['debt_proxy_used']:
            st.warning("Long-term debt proxy used; other borrowings or lease obligations may be excluded.")
        st.caption("EBIT is reconstructed as pre-tax income plus reported interest expense; definitions may differ from Compustat.")
with tabs[1]:
    if valid:
        rows = [{'Ratio': LABELS[k], 'Value': fmt(k,ratios[k]), 'Model log-odds contribution': pred['contributions'].get(k,np.nan)} for k in FEATURES]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        for keys, heading in [([k for k in FEATURES if k not in MULTIPLES],'Percentage ratios'),([k for k in FEATURES if k in MULTIPLES],'Ratio multiples')]:
            st.subheader(heading)
            st.bar_chart(pd.Series({LABELS[k]:ratios[k]*(1 if k in MULTIPLES else 100) for k in keys}).dropna())
        st.subheader('Underlying accounts (USD millions)')
        st.dataframe(pd.DataFrame([{'Account':k,'USD millions':v/1e6} for k,v in result['accounts'].items() if k!='Debt Source']),hide_index=True)
        st.caption('Contributions are relative to the training mean in log-odds units, not percentage-point effects. Missing accounts are not replaced with zero.')
with tabs[2]:
    if valid:
        h = result['history'].set_index('Fiscal period')
        metric = st.selectbox('Financial ratio', FEATURES, format_func=lambda k:LABELS[k])
        st.line_chart(h[metric]*(1 if metric in MULTIPLES else 100))
        st.caption('Units: multiples' if metric in MULTIPLES else 'Units: percent')
        st.subheader('Historical model-implied loss probability (%)')
        st.line_chart(h['Loss probability']*100)
        st.dataframe(h[['Debt source']], use_container_width=True)
        st.caption('Missing periods are not imputed. Debt proxies may vary by year.')
        st.caption('Retrospective scores using currently available annual statements; not a point-in-time backtest.')
with tabs[3]:
    st.write('Enter comparable company tickers. Peer medians use the stored SEC snapshot, not WRDS data.')
    with st.form('peers'):
        text = st.text_input('Peer tickers, comma separated', 'ADBE, META, GOOGL' if selected=='MSFT' else '')
        run = st.form_submit_button('Compare peers')
    if run:
        st.session_state.peer_request = (selected, list(dict.fromkeys(x.strip().upper() for x in text.split(',') if x.strip() and x.strip().upper()!=selected))[:5])
    request = st.session_state.get('peer_request')
    if valid and request and request[0]==selected:
        peers = []
        for t in request[1]:
            with st.spinner(f'Loading {t}…'):
                r=fetch(t)
            if 'error' in r:
                st.caption(f'{t}: {r["error"]}')
                continue
            if r['industry']!=result['industry']:
                st.caption(f'{t}: industry differs ({r["industry"]}); retained as user-selected comparison.')
            peers.append(r)
        if peers:
            p = pd.DataFrame([r['ratios'] for r in peers], index=[r['ticker'] for r in peers])
            st.dataframe(pd.DataFrame([{'Ratio':LABELS[k],selected:fmt(k,ratios[k]),'Peer median':fmt(k,p[k].median()),'Available peers':int(p[k].count())} for k in FEATURES]),hide_index=True)
            m=st.selectbox('Compare ratio',FEATURES,format_func=lambda k:LABELS[k])
            st.bar_chart(pd.Series({selected:ratios[m],**p[m].to_dict()}).dropna()*(1 if m in MULTIPLES else 100))
            st.dataframe(pd.DataFrame([{'Ticker':r['ticker'],'Fiscal period':r['fiscal_date'].strftime('%Y-%m-%d'),'Industry':r['industry']} for r in peers]),hide_index=True)
            st.caption('Peer periods can differ; medians exclude missing values and the selected company. This is a selected peer benchmark, not a comprehensive industry average.')
with tabs[4]:
    if valid:
        st.write('Adjust ratios independently to explore model sensitivity. These hypothetical scenarios need not constitute consistent financial statements.')
        if pred['probability'] is None:
            st.info('Enter hypothetical values for missing ratios to explore a scenario; these are not company-reported values.')
        scenario={}
        for k in FEATURES:
            multiplier=1 if k in MULTIPLES else 100
            v=ratios[k]*multiplier if np.isfinite(ratios[k]) else 0.0
            scenario[k]=st.number_input(LABELS[k]+(' (x)' if k in MULTIPLES else ' (%)'),value=float(v),key=f'{selected}_{k}')/multiplier
        s=predict_financial_health(scenario,params)
        st.metric('Hypothetical loss probability',f"{s['probability']:.2%}")
        st.write(s['classification'])
        st.caption('Model applies the original training clipping boundaries and scaling parameters.')
with tabs[5]:
    st.subheader('Historical model performance')
    metrics=pd.DataFrame({'Validation':params['validation_metrics'],'Testing':params['testing_metrics']}).drop(index='Threshold',errors='ignore')
    st.dataframe(metrics.style.format('{:.4f}'),use_container_width=True)
    st.bar_chart(metrics.loc[['Accuracy','Precision','Recall','F1 Score','ROC-AUC']])
    st.write(f"Training: {params['training_observations']:,} observations (2005–2017); validation: {params['validation_observations']:,} (2019–2020); testing: {params['testing_observations']:,} (2022–2024).")
    st.caption('Historical complete-case Compustat sample. Test performance does not establish performance on future SEC-based predictions.')
with tabs[6]:
    st.subheader('Financial concepts and user guide')
    st.markdown('''Enter a supported ticker and click **Analyze company**. View ratios and historical trends, compare selected peers, or explore hypothetical scenarios.

- Debt-to-Assets = (current debt + long-term debt) / ending assets. Long-term debt proxies may exclude short-term borrowings or leases.
- ROA = net income / ending assets.
- Revenue Growth = current annual revenue / prior annual revenue − 1.
- Asset Turnover = revenue / ending assets.
- Adjusted Interest Coverage = (pre-tax income + interest expense) / max(interest expense, 0.001 × ending assets). This is a modeling adjustment, not the conventional ratio.
- OCF-to-Assets = operating cash flow / ending assets.

The logistic regression estimates next-year loss probability after clipping ratios at training percentiles and standardizing. High Risk means probability at least 35%, a threshold selected on validation F1-score.

Limitations: missing data, complete-case selection bias, differences in accounting definitions, SEC versus Compustat accounting definitions, debt proxies, reconstructed EBIT, snapshot staleness, historical restatements, and changing economic conditions. No exact publication dates were available for training. This is an educational accounting loss predictor, not an investment recommendation or default model.''')
with tabs[7]:
    st.write('Application and notebook Python source code (no raw WRDS records).')
    for filename in ['app.py','financial_engine.py','training_code.py','integration_code.py','sec_integration_code.py']:
        with st.expander(filename):
            if (ROOT/filename).exists():
                st.code((ROOT/filename).read_text(),language='python')
            else: st.warning('Source file not included.')
    st.caption('Notebook source includes the final testing, model export and verification sections. Colab-specific commands require a Colab runtime.')
with tabs[8]:
    st.markdown('''- [WRDS Compustat](https://wrds-www.wharton.upenn.edu/) — historical model training only.
- [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) — stored annual financial accounts and filing metadata used for deployment. Snapshot, not live data.\n- [Yahoo Finance](https://finance.yahoo.com/) via yfinance — original prototype and cross-source comparison only; not queried by the deployed app.
- Python, pandas, NumPy, Streamlit, scikit-learn, Matplotlib, seaborn and statsmodels — data analysis, model training and visualization.
- AC420 lecture materials and project instructions — Professor Peter Wysocki.
- ChatGPT — assistance with methodology, Python code drafting, debugging, and application development.

No raw Compustat records are served by this application.''')
