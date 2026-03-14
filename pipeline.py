import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import os

def load_and_clean_data(trades_path, sentiment_path):
    print("Loading data...")
    trades = pd.read_csv(trades_path)
    sentiment = pd.read_csv(sentiment_path)
    
    trades = trades.drop_duplicates(subset="Trade ID")
    
    numeric_cols = ["Execution Price", "Size Tokens", "Size USD", "Start Position", "Closed PnL", "Fee"]
    for col in numeric_cols:
        if col in trades.columns:
            trades[col] = pd.to_numeric(trades[col], errors="coerce")
            
    trades["Timestamp"] = pd.to_datetime(trades["Timestamp"], unit="ms")
    trades["Date"] = trades["Timestamp"].dt.date
    
    if "date" in sentiment.columns:
        sentiment["date"] = pd.to_datetime(sentiment["date"])
        sentiment["Date"] = sentiment["date"].dt.date
    elif "timestamp" in sentiment.columns:
        sentiment["timestamp"] = pd.to_datetime(sentiment["timestamp"])
        sentiment["Date"] = sentiment["timestamp"].dt.date
        
    merged = trades.merge(
        sentiment[["Date", "classification", "value"]],
        on="Date",
        how="left"
    )
    merged['classification'] = merged['classification'].fillna('Unknown')
    merged['value'] = merged['value'].fillna(-1)
    
    merged["win"] = merged["Closed PnL"] > 0
    merged["direction"] = merged["Side"].map({"BUY": 1, "SELL": -1})
    
    return merged

def prepare_modeling_data(merged):
    print("Preparing predictive modeling data...")
    # Daily aggregation per trader
    daily_stats = merged.groupby(["Account", "Date"]).agg(
        daily_pnl=("Closed PnL", "sum"),
        trades_count=("Trade ID", "count"),
        avg_trade_size=("Size USD", "mean"),
        win_rate=("win", "mean"),
        sentiment_value=("value", "first"),
        sentiment_class=("classification", "first")
    ).reset_index()
    
    # Sort by account and date to shift for next day prediction
    daily_stats = daily_stats.sort_values(by=["Account", "Date"])
    
    # Create target: next day PnL bucket
    daily_stats["next_day_pnl"] = daily_stats.groupby("Account")["daily_pnl"].shift(-1)
    
    # Drop rows without a next day
    valid_data = daily_stats.dropna(subset=["next_day_pnl"])
    
    # Bucket the target: 0 (Loss -> strictly less than 0), 1 (Profit -> >= 0)
    valid_data = valid_data.copy()
    valid_data["target_bucket"] = (valid_data["next_day_pnl"] >= 0).astype(int)
    
    # Features: trades_count, avg_trade_size, win_rate, sentiment_value
    # Encode sentiment class as integer (Fear=0, Greed=1, Neutral=2, etc just as proxy)
    sentiment_map = {c: i for i, c in enumerate(valid_data["sentiment_class"].unique())}
    valid_data["sentiment_encoded"] = valid_data["sentiment_class"].map(sentiment_map)
    
    features = ["trades_count", "avg_trade_size", "win_rate", "sentiment_value", "sentiment_encoded"]
    X = valid_data[features].fillna(0)
    y = valid_data["target_bucket"]
    
    return X, y, valid_data

def train_predictive_model(X, y):
    print("Training predictive model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Model Accuracy: {acc:.4f}")
    
    # Save model and feature names
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/rf_model.pkl')
    
    return model, X_test, y_test, preds

def perform_clustering(merged):
    print("Performing trader clustering...")
    trader_stats = merged.groupby("Account").agg(
        total_trades=("Trade ID", "count"),
        total_pnl=("Closed PnL", "sum"),
        avg_trade_size=("Size USD", "mean"),
        win_rate=("win", "mean")
    ).reset_index()
    
    # Filter out extremely small accounts to avoid outliers messing up clusters
    trader_stats = trader_stats[trader_stats['total_trades'] >= 5]
    
    features = ["total_trades", "total_pnl", "avg_trade_size", "win_rate"]
    X_cluster = trader_stats[features].fillna(0)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    trader_stats["cluster"] = kmeans.fit_predict(X_scaled)
    
    cluster_names = {
        0: "Archetype A",
        1: "Archetype B",
        2: "Archetype C",
        3: "Archetype D"
    }
    
    # Try to assign meaningful names based on centroids
    # Just generic names for now, dashboard can interpret them
    trader_stats["cluster_name"] = trader_stats["cluster"].map(cluster_names)
    
    os.makedirs('data', exist_ok=True)
    trader_stats.to_csv('data/trader_clusters.csv', index=False)
    merged.to_csv('data/processed_merged.csv', index=False)
    
    return trader_stats

def main():
    trades_path = "historical_data.csv"
    sentiment_path = "fear_greed_index.csv"
    
    if not os.path.exists(trades_path) or not os.path.exists(sentiment_path):
        print("Data files not found. Please ensure they exist.")
        return
        
    merged = load_and_clean_data(trades_path, sentiment_path)
    X, y, eval_df = prepare_modeling_data(merged)
    train_predictive_model(X, y)
    perform_clustering(merged)
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
