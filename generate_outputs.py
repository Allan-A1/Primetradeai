import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def create_outputs():
    os.makedirs('outputs', exist_ok=True)
    
    # Load Data
    merged = pd.read_csv('data/processed_merged.csv')
    clusters = pd.read_csv('data/trader_clusters.csv')
    
    # Table 1: Sentiment vs PnL Breakdown
    sentiment_agg = merged.groupby("classification").agg(
        avg_pnl=("Closed PnL", "mean"),
        volatility=("Closed PnL", "std"),
        total_trades=("Trade ID", "count")
    ).reset_index().round(2)
    sentiment_agg.to_csv('outputs/sentiment_pnl_summary.csv', index=False)
    
    # Chart 1: Average PnL by Sentiment
    plt.figure(figsize=(10, 6))
    sns.barplot(data=sentiment_agg, x='classification', y='avg_pnl', 
                order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'], 
                palette='RdYlGn')
    plt.title('Average PnL by Market Sentiment')
    plt.xlabel('Sentiment')
    plt.ylabel('Average PnL (USD)')
    plt.tight_layout()
    plt.savefig('outputs/pnl_by_sentiment.png')
    plt.close()
    
    # Chart 2: PnL Volatility by Sentiment
    plt.figure(figsize=(10, 6))
    sns.barplot(data=sentiment_agg, x='classification', y='volatility', 
                order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'], 
                palette='Reds')
    plt.title('PnL Volatility (Risk) by Market Sentiment')
    plt.xlabel('Sentiment')
    plt.ylabel('Standard Deviation of PnL')
    plt.tight_layout()
    plt.savefig('outputs/volatility_by_sentiment.png')
    plt.close()

    # Table 2: Archetype Summary
    # Filtering for only the traders that are clustered
    cluster_summary = clusters.groupby("cluster").agg(
        Avg_Win_Rate=("win_rate", "mean"),
        Avg_Trades=("total_trades", "mean"),
        Avg_Size_USD=("avg_trade_size", "mean"),
        Total_Accounts=("Account", "count")
    ).round(2).reset_index()
    cluster_summary.to_csv('outputs/archetype_summary.csv', index=False)
    
    # Chart 3: Cluster Distributions (Trades vs Win Rate)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=clusters, x='total_trades', y='win_rate', hue='cluster', size='avg_trade_size', sizes=(20, 400), palette='tab10', alpha=0.7)
    plt.xscale('log')
    plt.title('Trader Archetypes: Trade Frequency vs Win Rate')
    plt.xlabel('Total Trades (Log Scale)')
    plt.ylabel('Win Rate')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('outputs/trader_clusters.png')
    plt.close()

    # Chart 4: Model Feature Importances
    if os.path.exists('models/rf_model.pkl'):
        model = joblib.load('models/rf_model.pkl')
        features = ["trades_count", "avg_trade_size", "win_rate", "sentiment_value", "sentiment_encoded"]
        importances = model.feature_importances_
        feature_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values(by="Importance", ascending=False)
        feature_df.to_csv('outputs/feature_importances.csv', index=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=feature_df, x='Importance', y='Feature', palette='viridis')
        plt.title('Predictive Model: Feature Importances')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig('outputs/feature_importances.png')
        plt.close()
        print("Model feature importances saved.")
        
    print("Static charts and tables generated successfully in outputs/ directory.")

if __name__ == "__main__":
    create_outputs()
