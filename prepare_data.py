import pandas as pd

print("🔄 Loading data...")

daily = pd.read_csv("salesdaily.csv")
weekly = pd.read_csv("salesweekly.csv")
monthly = pd.read_csv("salesmonthly.csv")

daily['datum'] = pd.to_datetime(daily['datum'])
weekly['datum'] = pd.to_datetime(weekly['datum'])
monthly['datum'] = pd.to_datetime(monthly['datum'])

drug_cols = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']

# Features
daily['month'] = daily['datum'].dt.month
daily['weekday'] = daily['datum'].dt.weekday

# Lag features
for d in drug_cols:
    daily[f'{d}_lag1'] = daily[d].shift(1)
    daily[f'{d}_lag7'] = daily[d].shift(7)

# Merge weekly & monthly
df = daily.merge(weekly, on='datum', suffixes=('','_weekly'), how='left')
df = df.merge(monthly, on='datum', suffixes=('','_monthly'), how='left')

df.fillna(method='bfill', inplace=True)

df.to_csv("final_data.csv", index=False)

print("✅ final_data.csv created")