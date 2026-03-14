Prime Trade: Trader Behavior & Market Sentiment Analysis

This project implements an end-to-end data analysis pipeline to study the relationship between market sentiment and trader behavior on the Hyperliquid exchange.

The system integrates historical trading data with the Bitcoin Fear & Greed Index to analyze profitability patterns, segment traders into behavioral archetypes, and build a predictive model for trader profitability.

The project also includes an interactive dashboard for exploring insights and results.

Repository Structure
PrimeTrade-Sentiment-Analysis/

historical_data.csv        # Raw trader execution data
fear_greed_index.csv       # Bitcoin Fear & Greed sentiment dataset

pipeline.py                # Data cleaning, feature engineering, clustering, ML model
generate_outputs.py        # Generates charts and summary tables
app.py                     # Streamlit interactive dashboard

models/                    # Saved machine learning models
data/                      # Processed datasets used by dashboard
outputs/                   # Generated charts and summary tables
Setup and Installation
Required Libraries

Install the required dependencies:

pip install pandas numpy scikit-learn matplotlib seaborn plotly streamlit joblib
Running the Data Pipeline

Execute the main pipeline script to perform the following:

Data cleaning

Feature engineering

Trader clustering

Predictive model training

python pipeline.py

The script will generate:

processed datasets

trained models

artifacts needed for visualization

Generating Static Outputs

To generate charts and summary tables for reporting:

python generate_outputs.py

This will populate the outputs/ directory with files such as:

outputs/

pnl_by_sentiment.png
volatility_by_sentiment.png
trader_clusters.png
feature_importances.png

archetype_summary.csv
sentiment_pnl_summary.csv
Running the Interactive Dashboard

Launch the Streamlit application:

streamlit run app.py

The dashboard will open in your browser:

http://localhost:8501

The dashboard enables interactive exploration of:

trader archetypes

sentiment effects

profitability trends

model predictions

Analysis Write-up
Methodology
1. Data Integration

The trading execution dataset (historical_data.csv) was merged with the Bitcoin Fear & Greed Index (fear_greed_index.csv) at a daily resolution.

The sentiment index serves as a proxy for market psychology and risk appetite.

2. Feature Engineering

Several behavioral metrics were constructed for each trader:

Total Trades – trading activity level

Average Trade Size – capital exposure

Win Rate – historical trade success rate

Daily PnL – realized profitability

Market sentiment categories were also encoded numerically:

Sentiment	Value
Extreme Fear	0
Fear	1
Neutral	2
Greed	3
Extreme Greed	4

This allows the sentiment signal to be used as a feature in predictive models.

3. Behavioral Clustering

Traders with at least five trades were segmented using the K-Means clustering algorithm.

The clustering model grouped traders based on behavioral characteristics such as:

trade frequency

average trade size

win rate

This resulted in four distinct trader archetypes, representing different trading strategies and risk profiles.

4. Predictive Modeling

A Random Forest Classifier was trained to predict the following outcome:

Will the trader be profitable on the next trading day?

The model uses features including:

trader win rate

trade size

trading frequency

sentiment value

The model produces probability scores for next-day profitability.

Key Insights
1. Greed Markets Increase Profitability but Also Risk

Exploratory analysis shows that average PnL is highest during Greed and Extreme Greed periods.

However, these same periods also exhibit higher volatility in returns, indicating that traders take larger risks during bullish sentiment.

This results in heavy-tailed outcomes where both large gains and large losses become more frequent.

2. High Trading Volume Does Not Guarantee Profitability

Clustering analysis reveals distinct behavioral patterns among traders.

One cluster of high-frequency traders underperforms compared to lower-frequency traders.

This suggests that excessive trading can reduce profitability through:

increased transaction costs

overexposure to market noise

Traders with lower frequency but higher precision ("sniper" traders) demonstrate better consistency.

3. Market Sentiment is a Strong Predictor of Trading Outcomes

Feature importance analysis from the Random Forest model indicates that:

Sentiment value

Trader win rate

are among the most influential predictors of next-day profitability.

This suggests that market psychology and trader discipline together shape performance outcomes.

Strategy Recommendations
1. Sentiment-Based Risk Management

Trading systems should dynamically adjust risk exposure based on sentiment regimes.

During Extreme Fear periods:

reduce leverage

tighten stop losses

lower position sizes

This helps mitigate downside risk during highly volatile conditions.

2. Archetype-Based Capital Allocation

For prop trading firms or copy-trading platforms, capital allocation should prioritize traders belonging to the "Sniper" archetype.

These traders exhibit:

lower trade frequency

higher win rates

more consistent trade sizes

In contrast, high-frequency "Whale" traders often generate excessive volatility in returns.

3. Automated Trading Risk Controls

The predictive model's probability output can be used to implement automated trading brakes.

Example rule:

If predicted probability of next-day profitability < 40%
Pause trading for that account.

This approach prevents trading during unfavorable market regimes and protects capital.

Conclusion

This project demonstrates that market sentiment plays a significant role in shaping trader behavior and profitability.

Key findings include:

Greed markets increase both profits and risk

High trading frequency does not guarantee performance

Sentiment signals improve predictive modeling of trader outcomes

By combining behavioral analysis, clustering techniques, and machine learning models, this framework provides actionable insights for improving trading strategies and risk management.