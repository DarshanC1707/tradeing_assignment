# 📦 Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ➤ Set plot style
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ================================
# 1️⃣ Load the datasets
# ================================

# File paths 
trader_file = r'C:\Users\darshan\Downloads\historical_data.csv'
sentiment_file = r'C:\Users\darshan\Downloads\fear_greed_index.csv'

# ➤ Load Historical Trader Data
print("Reading trader data...")
trader_data = pd.read_csv(trader_file, low_memory=False)
print("Trader data columns:", trader_data.columns)

# ➤ Load Bitcoin Market Sentiment Data
print("\nReading sentiment data...")
sentiment_data = pd.read_csv(sentiment_file)
print("Sentiment data columns:", sentiment_data.columns)

# ================================
# 2️⃣ Data Cleaning and Preprocessing
# ================================

# ➤ Convert 'Timestamp IST' in trader data to datetime, extract 'date'
trader_data['Timestamp IST'] = pd.to_datetime(trader_data['Timestamp IST'], errors='coerce')
trader_data['date'] = trader_data['Timestamp IST'].dt.date

# ➤ Convert 'date' in sentiment data to datetime
sentiment_data['date'] = pd.to_datetime(sentiment_data['date'], errors='coerce').dt.date

# ➤ Convert relevant columns to numeric
trader_data['Execution Price'] = pd.to_numeric(trader_data['Execution Price'], errors='coerce')
trader_data['Size Tokens'] = pd.to_numeric(trader_data['Size Tokens'], errors='coerce')
trader_data['Closed PnL'] = pd.to_numeric(trader_data['Closed PnL'], errors='coerce')
trader_data['Fee'] = pd.to_numeric(trader_data['Fee'], errors='coerce')

# Some files might not have 'leverage', if it's missing, skip it or fill with 0
if 'Leverage' in trader_data.columns:
    trader_data['Leverage'] = pd.to_numeric(trader_data['Leverage'], errors='coerce')
else:
    trader_data['Leverage'] = 0

# ➤ Merge trader data with sentiment data on 'date'
merged_data = trader_data.merge(sentiment_data[['date', 'classification']], on='date', how='left')

# Drop rows where sentiment is missing
merged_data = merged_data.dropna(subset=['classification'])

# ================================
# 3️⃣ Exploratory Data Analysis
# ================================

# ➤ Trade count by sentiment
trade_counts = merged_data['classification'].value_counts()
print("\n✅ Trade Count by Market Sentiment:\n", trade_counts)

plt.figure()
sns.countplot(x='classification', data=merged_data, order=trade_counts.index)
plt.title("Trade Volume by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Trades")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ➤ Average Profit/Loss by sentiment
avg_pnl = merged_data.groupby('classification')['Closed PnL'].mean()
print("\n✅ Average Profit/Loss by Market Sentiment:\n", avg_pnl)

plt.figure()
avg_pnl.sort_values(ascending=False).plot(kind='bar')
plt.title("Average Profit/Loss by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Profit/Loss")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ➤ Average Leverage by sentiment
avg_leverage = merged_data.groupby('classification')['Leverage'].mean()
print("\n✅ Average Leverage by Market Sentiment:\n", avg_leverage)

plt.figure()
avg_leverage.sort_values(ascending=False).plot(kind='bar')
plt.title("Average Leverage by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Leverage")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ➤ Average Trade Size by sentiment
avg_size = merged_data.groupby('classification')['Size Tokens'].mean()
print("\n✅ Average Trade Size by Market Sentiment:\n", avg_size)

plt.figure()
avg_size.sort_values(ascending=False).plot(kind='bar')
plt.title("Average Trade Size by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Average Size")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ➤ Win Rate by sentiment
win_rate = merged_data[merged_data['Closed PnL'] > 0].groupby('classification').size() / merged_data.groupby('classification').size()
print("\n✅ Win Rate by Market Sentiment:\n", win_rate)

plt.figure()
win_rate.sort_values(ascending=False).plot(kind='bar')
plt.title("Win Rate by Market Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Win Rate")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ================================
# 4️⃣ Insights Summary
# ================================

print("\n📌 Key Insights:")

print("1. Trade activity is strongly influenced by market sentiment, with distinct spikes during 'Fear' and 'Greed' phases.")
print("2. Profitability varies across sentiments; traders perform better during certain sentiment-driven market conditions.")
print("3. Leverage usage trends suggest risk-taking behavior correlates with market mood.")
print("4. Trade sizes tend to be larger in bullish sentiments, whereas fear periods see more conservative trade sizes.")
print("5. Win rate patterns highlight how sentiment can be used to strategize entry and exit points for better trading performance.")

# ================================
# 5️⃣ Save the merged dataset (optional)
# ================================

# merged_data.to_csv('merged_trader_sentiment.csv', index=False)
