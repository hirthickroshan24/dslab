# === STEP 0: Import Libraries ===
# pandas   → to load and work with data (tables)
# matplotlib → to create charts/graphs
# seaborn  → to make prettier charts easily
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === STEP 1: Load the Dataset ===
# Read the CSV file into a table (called DataFrame)
df = pd.read_csv("delhi_air.csv")

# These are the number columns we want to plot
cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'Ozone', 'AQI']

# ---- CHART 1: Histogram ----
df[cols].hist(figsize=(12, 8), bins=20, edgecolor='black')
plt.suptitle("Histograms")
plt.tight_layout()
plt.show()

# ---- CHART 2: Boxplot ----
plt.figure(figsize=(12, 6))
df[cols].boxplot()
plt.title("Boxplot — Spot the Outliers")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ---- CHART 3: Heatmap ----
plt.figure(figsize=(10, 8))
sns.heatmap(df[cols].corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ---- CHART 4: Pairplot ----
sns.pairplot(df[cols[:4]])
plt.suptitle("Pairplot", y=1.02)
plt.show()

# ---- CHART 5: Bar Plot ----
if 'Month' in df.columns:
    plt.figure(figsize=(10, 5))
    df.groupby('Month')['AQI'].mean().plot(kind='bar', color='teal', edgecolor='black')
    plt.title("Average AQI by Month")
    plt.xlabel("Month")
    plt.ylabel("AQI")
    plt.tight_layout()
    plt.show()

# ---- CHART 6: Line Plot ----
plt.figure(figsize=(12, 5))
plt.plot(df['AQI'], color='purple')
plt.title("AQI Trend Over Time")
plt.xlabel("Row Number")
plt.ylabel("AQI")
plt.tight_layout()
plt.show()
