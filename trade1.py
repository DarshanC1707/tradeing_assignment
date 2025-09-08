import pandas as pd
import matplotlib.pyplot as plt

# -------------------------
# File paths – update these
trader_file = r'C:\Users\darshan\Downloads\historical_data.csv'
sentiment_file = r'C:\Users\darshan\Downloads\fear_greed_index.csv'

# -------------------------
# Load Trader Data
print("Reading trader data...")
trader_data = pd.read_csv(trader_file)
print("Trader data columns:", trader_data.columns)

# Load Sentiment Data
print("\nReading sentiment data...")
sentiment_data = pd.read_csv(sentiment_file)
print("Sentiment data columns:", sentiment_data.columns)

# -------------------------
# Convert timestamps to datetime & normalize to remove time component
print("\nProcessing dates...")

# Trader data
trader_data['Timestamp IST'] = pd.to_datetime(trader_data['Timestamp IST'], errors='coerce')
trader_data['trade_date'] = trader_data['Timestamp IST'].dt.normalize()

# Sentiment data
sentiment_data['date'] = pd.to_datetime(sentiment_data['date'], format='%d-%m-%Y', errors='coerce')
sentiment_data['sentiment_date'] = sentiment_data['date'].dt.normalize()

# -------------------------
# Merge datasets on normalized date
print("\nMerging datasets...")
merged_data = pd.merge(
    trader_data,
    sentiment_data,
    left_on='trade_date',
    right_on='sentiment_date',
    how='left'
)
print("Merged data columns:", merged_data.columns)

# Check if merge brought in sentiment classification
print("Number of trades with sentiment:", merged_data['classification'].notnull().sum())

# -------------------------
# Check leverage data
if 'Leverage' in merged_data.columns:
    print("\nLeverage info:")
    print("Total entries:", len(merged_data))
    print("Missing leverage entries:", merged_data['Leverage'].isnull().sum())
    print("Entries with leverage > 0:", (merged_data['Leverage'] > 0).sum())
else:
    print("\nLeverage column not found!")

# -------------------------
# Optional: order sentiment for consistent plotting
sentiment_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']

# -------------------------
# Analysis 1 – Trade Volume by Market Sentiment
volume_by_sentiment = merged_data.groupby('classification').size().reindex(sentiment_order)
plt.figure(figsize=(8,6))
volume_by_sentiment.plot(kind='bar')
plt.title("Trade Volume by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Trades")
plt.tight_layout()
plt.show()
print("Graph 1: Trade Volume by Market Sentiment")

# -------------------------
# Analysis 2 – Average PnL by Market Sentiment
pnl_by_sentiment = merged_data.groupby('classification')['Closed PnL'].mean().reindex(sentiment_order)
plt.figure(figsize=(8,6))
pnl_by_sentiment.plot(kind='bar')
plt.title("Average PnL by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Closed PnL")
plt.tight_layout()
plt.show()
print("Graph 2: Average PnL by Market Sentiment")

# -------------------------
# Analysis 3 – Average Leverage by Market Sentiment
if 'Leverage' in merged_data.columns and (merged_data['Leverage'] > 0).sum() > 0:
    leverage_by_sentiment = merged_data.groupby('classification')['Leverage'].mean().reindex(sentiment_order)
    plt.figure(figsize=(8,6))
    leverage_by_sentiment.plot(kind='bar')
    plt.title("Average Leverage by Market Sentiment")
    plt.xlabel("Sentiment")
    plt.ylabel("Average Leverage")
    plt.tight_layout()
    plt.show()
    print("Graph 3: Average Leverage by Market Sentiment")
else:
    print("\nGraph 3 skipped: Leverage data is missing or negligible.")

# -------------------------
# Analysis 4 – Average Trade Size by Market Sentiment
size_by_sentiment = merged_data.groupby('classification')['Size USD'].mean().reindex(sentiment_order)
plt.figure(figsize=(8,6))
size_by_sentiment.plot(kind='bar')
plt.title("Average Trade Size by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Trade Size (USD)")
plt.tight_layout()
plt.show()
print("Graph 4: Average Trade Size by Market Sentiment")

# -------------------------
# Analysis 5 – Win Rate by Market Sentiment
merged_data['Win'] = merged_data['Closed PnL'] > 0
win_rate = merged_data.groupby('classification')['Win'].mean().reindex(sentiment_order)
plt.figure(figsize=(8,6))
win_rate.plot(kind='bar')
plt.title("Win Rate by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Win Rate")
plt.tight_layout()
plt.show()
print("Graph 5: Win Rate by Market Sentiment")

# -------------------------
print("\nAll analyses complete. Check the graphs above.")
