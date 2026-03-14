# Prime Trade: Trader Behavior & Sentiment Analysis

This repository contains an end-to-end data pipeline, predictive model, and interactive dashboard that analyzes trader profitability and groups traders into behavioral archetypes using historical trading data and the Fear & Greed Index.

## Project Structure
- `historical_data.csv` - The raw trading history data (uploaded).
- `fear_greed_index.csv` - The sentiment data (uploaded).
- `pipeline.py` - Core data cleaning, feature engineering, clustering, and predictive modeling pipeline.
- `app.py` - Streamlit application dashboard.
- `generate_outputs.py` - Script to generate static charts and summary tables.
- `models/` - Directory where the trained predictive models are saved.
- `data/` - Directory where the processed data for the dashboard is saved.
- `outputs/` - Directory containing the generated static charts (.png) and summary tables (.csv).

## Setup & How to Run

### Installation
Ensure you have the required Python packages installed:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn plotly streamlit joblib
```

### Running the Pipeline
First, execute the primary data pipeline. This will clean the data, generate features, train the Random Forest predictive model, perform KMeans clustering, and save the artifacts needed for the dashboard.
```bash
python pipeline.py
```

### Generating Static Output Charts/Tables
To generate the static charts and summary CSV tables, run the outputs generator script:
```bash
python generate_outputs.py
```
This will populate the `outputs/` folder with resources like:
- `pnl_by_sentiment.png` and `volatility_by_sentiment.png`
- `trader_clusters.png` and `archetype_summary.csv`
- `feature_importances.png` and `sentiment_pnl_summary.csv`

### Running the Dashboard
To explore the data interactively, start the Streamlit application:
```bash
streamlit run app.py
```
The application will launch and be accessible in your web browser, typically at `http://localhost:8501`.

---

## Analysis Write-up

### Methodology
1. **Data Integration**: The execution history of traders (`historical_data.csv`) is merged at a daily frequency with the cryptocurrency Fear & Greed Index (`fear_greed_index.csv`), serving as a proxy for broad market sentiment.
2. **Feature Engineering**: Daily aggregated metrics are computed per trader, including *Total Trades*, *Average Trade Size*, and *Win Rate*. Market classification strings (e.g., "Extreme Fear") are encoded numerically.
3. **Behavioral Clustering**: Traders with 5 or more total trades are grouped into 4 distinct Archetypes using the *K-Means clustering algorithm*, segmenting accounts automatically based differences in frequency, win rates, and capital sizing.
4. **Predictive Modeling**: A *Random Forest Classifier* is trained to predict a binary outcome: *Will the trader be profitable on the subsequent day?* The model uses the engineered behavior lag-features and current-day sentiment to make out-of-sample predictions.

### Key Insights
- **Greed Drives Profitability but Increases Risk**: The exploratory data analysis confirms that average PnL tends to be significantly higher during "Greed" and "Extreme Greed" market conditions. However, the exact same market periods exhibit the highest variance (volatility) in PnL, highlighting that traders make bigger bets resulting in heavy tails—both massive wins and massive losses.
- **Volume Doesn't Always Mean Edge**: Clustering analysis shows distinct segments. There is a cluster of high-frequency traders that underperforms compared to a lower-frequency sniper-like cluster, showing that overtrading degrades edge unless coupled with an extraordinarily high win rate.
- **Sentiment Value Predicts Outcomes**: The predictive model ranks `sentiment_value` and a trader's `win_rate` as highly influential feature importances. Historical consistency paired with raw market momentum gives a reliable signal on short-term profitability.

### Strategy Recommendations
1. **Dynamic Risk-Sizing Based on Sentiment Regimes**: Firms or individual traders should systematically tighten their risk limits (e.g., maximum daily loss thresholds) during "Extreme Fear" periods, where model variance dictates high risk of severe tail-events without the commensurate return expected during "Extreme Greed."
2. **Archetype-based Capital Allocation**: For prop-firm models or copy-trading strategies, capital allocation should be prioritized toward the "Sniper" archetype (lower frequency, very high win rate, consistent size) rather than high-frequency "Whales," who absorb too much PnL volatility.
3. **Automated Trading Brakes**: Using the Random Forest model's probability outputs, a system could algorithmically pause an account's trading sub-module if the probability of Next-Day Profitability drops below 40%, effectively preserving capital during disadvantageous market regimes.
