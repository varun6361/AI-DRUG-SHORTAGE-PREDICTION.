import pandas as pd
from xgboost import XGBClassifier
import pickle

# Load data
df = pd.read_csv("salesdaily.csv")

df['datum'] = pd.to_datetime(df['datum'])
df = df.sort_values(by='datum')

drug_cols = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']

models = {}

for drug in drug_cols:
    
    df[f'{drug}_lag1'] = df[drug].shift(1)
    df[f'{drug}_lag7'] = df[drug].shift(7)
    
    df['month'] = df['datum'].dt.month
    df['weekday'] = df['datum'].dt.weekday
    
    df[f'{drug}_shortage'] = (df[drug] > df[drug].rolling(7).mean()*1.2).astype(int)
    
    temp = df.dropna()
    
    X = temp[[f'{drug}_lag1', f'{drug}_lag7', 'month', 'weekday']]
    y = temp[f'{drug}_shortage']
    
    model = XGBClassifier()
    model.fit(X, y)
    
    models[drug] = model

# Save models
pickle.dump(models, open("drug_models.pkl", "wb"))

print("✅ Models saved successfully")