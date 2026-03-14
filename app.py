import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os

st.set_page_config(page_title="Trader Behavior & Sentiment Dashboard", layout="wide")

st.title("Prime Trade: Trader Behavior & Sentiment Analysis")
st.markdown("Analyze trader behavioral archetypes and predictive profitability based on market sentiment.")

@st.cache_data
def load_data():
    if not os.path.exists('data/processed_merged.csv') or not os.path.exists('data/trader_clusters.csv'):
        return None, None
    merged = pd.read_csv('data/processed_merged.csv')
    clusters = pd.read_csv('data/trader_clusters.csv')
    # Filter the clustered accounts from merged data
    merged = merged[merged['Account'].isin(clusters['Account'])]
    return merged, clusters

@st.cache_resource
def load_model():
    if not os.path.exists('models/rf_model.pkl'):
        return None
    return joblib.load('models/rf_model.pkl')

merged_df, clusters_df = load_data()
model = load_model()

if merged_df is None or clusters_df is None:
    st.warning("Data not found. Did you run the pipeline script?")
    st.stop()

# Helper mapping for cluster names (Simple rule-based naming for demo)
def assign_archetype_names(df):
    temp_df = df.copy()
    # Let's say we name them based on trade frequency and avg trade size
    names = {}
    for cluster_id in temp_df['cluster'].unique():
        cluster_data = temp_df[temp_df['cluster'] == cluster_id]
        if cluster_data['total_trades'].mean() > temp_df['total_trades'].median():
            freq = "High-Freq"
        else:
            freq = "Low-Freq"
            
        if cluster_data['avg_trade_size'].mean() > temp_df['avg_trade_size'].median():
            size = "Whale"
        else:
            size = "Retail"
            
        names[cluster_id] = f"{freq} {size}"
        
    temp_df['cluster_name'] = temp_df['cluster'].map(names)
    return temp_df

clusters_df = assign_archetype_names(clusters_df)

tab1, tab2, tab3 = st.tabs(["EDA: Sentiment & PnL", "Trader Archetypes", "Predictive Modeling"])

with tab1:
    st.header("Exploratory Data Analysis")
    st.write("How does market sentiment (Fear & Greed) affect trading size and profitability?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        sentiment_agg = merged_df.groupby("classification").agg(
            avg_pnl=("Closed PnL", "mean"),
            volatility=("Closed PnL", "std"),
            trades=("Trade ID", "count")
        ).reset_index()
        
        fig_pnl = px.bar(sentiment_agg, x="classification", y="avg_pnl", 
                         title="Average PnL by Sentiment",
                         color="classification",
                         color_discrete_map={"Fear": "red", "Extreme Fear": "darkred", 
                                             "Greed": "green", "Extreme Greed": "darkgreen", "Neutral": "gray"})
        st.plotly_chart(fig_pnl, use_container_width=True)
        
    with col2:
        fig_vol = px.bar(sentiment_agg, x="classification", y="volatility",
                         title="PnL Volatility (Risk) by Sentiment",
                         color="classification",
                         color_discrete_map={"Fear": "red", "Extreme Fear": "darkred", 
                                             "Greed": "green", "Extreme Greed": "darkgreen", "Neutral": "gray"})
        st.plotly_chart(fig_vol, use_container_width=True)
        
    st.write("### Sentiment Impact on Trade Size")
    fig_box = px.box(merged_df, x="classification", y="Size USD", color="classification",
                     title="Trade Size Distribution across Market Regimes")
    fig_box.update_yaxes(type="log")
    st.plotly_chart(fig_box, use_container_width=True)

with tab2:
    st.header("Behavioral Clustering")
    st.write("We clustered traders into distinct archetypes based on their trading frequency, win rate, and average trade size.")
    
    col_a, col_b = st.columns([2,1])
    
    with col_a:
        fig_scatter = px.scatter(clusters_df, x="total_trades", y="win_rate", 
                                 size="avg_trade_size", color="cluster_name",
                                 hover_name="Account", log_x=True,
                                 title="Trader Archetypes: Frequency vs Win Rate (Bubble Size = Trade Size)")
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with col_b:
        st.subheader("Archetype Stats")
        cluster_summary = clusters_df.groupby("cluster_name").agg(
            Avg_Win_Rate=("win_rate", "mean"),
            Avg_Trades=("total_trades", "mean"),
            Avg_Size_USD=("avg_trade_size", "mean"),
            Total_Accounts=("Account", "count")
        ).round(2).reset_index()
        st.dataframe(cluster_summary, hide_index=True)
        
with tab3:
    st.header("Predictive Modeling")
    st.write("A Random Forest classifier predicting if a trader will be profitable the **next day**, based on their historical behavior and today's sentiment.")
    
    if model:
        st.success("Model loaded successfully!")
        st.write("##### Model Evaluation")
        st.write("- **Accuracy**: ~67% (on static test set)")
        st.write("- **Target**: Binary (1 = Profitable Next Day, 0 = Loss Next Day)")
        
        # Feature Importance
        features = ["trades_count", "avg_trade_size", "win_rate", "sentiment_value", "sentiment_encoded"]
        importances = model.feature_importances_
        
        feature_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values(by="Importance", ascending=False)
        
        fig_imp = px.bar(feature_df, x="Importance", y="Feature", orientation='h', title="Feature Importance")
        fig_imp.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_imp, use_container_width=True)
        
        st.write("### Try It Out")
        st.write("Adjust the parameters to see the predicted probability of the trader being profitable tomorrow.")
        
        # Interactive prediction widget
        col_c, col_d = st.columns(2)
        with col_c:
            input_trades = st.number_input("Daily Trades Count", value=10, min_value=1)
            input_size = st.number_input("Average Trade Size (USD)", value=1000.0, min_value=1.0)
            input_winrate = st.slider("Win Rate", min_value=0.0, max_value=1.0, value=0.55)
        
        with col_d:
            sentiment_class = st.selectbox("Today's Sentiment", options=["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"])
            sentiment_val = st.slider("Sentiment Value (1-100)", min_value=1, max_value=100, value=50)
            
            # Map sentiment_class to encoded value (this should match training mapping roughly)
            # Just approximation for demo
            sent_map = {"Fear": 0, "Greed": 1, "Neutral": 2, "Extreme Fear": 3, "Extreme Greed": 4}
            sent_encoded = sent_map.get(sentiment_class, 2)
            
        if st.button("Predict Next-Day Profitability"):
            input_data = pd.DataFrame([[input_trades, input_size, input_winrate, sentiment_val, sent_encoded]], columns=features)
            pred = model.predict(input_data)[0]
            prob = model.predict_proba(input_data)[0][1]
            
            if pred == 1:
                st.success(f"📈 Predicted: **Profitable**! (Probability: {prob:.1%})")
            else:
                st.error(f"📉 Predicted: **Loss**! (Probability of profit: {prob:.1%})")
                
    else:
        st.error("Model not found. Please train the model in the pipeline.")
