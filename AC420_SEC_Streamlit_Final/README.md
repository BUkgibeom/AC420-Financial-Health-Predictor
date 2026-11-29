# AC420 Financial Health Predictor
Boston University Questrom School of Business

Run `pip install -r requirements.txt` and `streamlit run app.py`.
The app calculates next-fiscal-year loss probabilities from a curated SEC EDGAR snapshot exported November 29, 2026 (37 supported companies, five annual periods each). No live API calls are required. Missing historical inputs remain unavailable. Long-term debt proxies may omit borrowings or leases; EBIT is reconstructed from pretax income plus interest. The original Compustat-trained model and 35% threshold are unchanged. Historical test metrics are not SEC deployment accuracy. Peer medians are selected-company comparisons, not industry benchmarks. Historical scores are retrospective, not a backtest. Yahoo Finance was used for the original prototype only.
Source code from the three Colab notebooks is provided for inspection, not executed by the app. Replace the SEC contact placeholder before rerunning the SEC source in Colab. No raw WRDS data included. Publish derived model parameters only if permitted by applicable access terms.
ChatGPT assisted with development and debugging.
