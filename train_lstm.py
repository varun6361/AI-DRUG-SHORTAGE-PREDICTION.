import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

print("🔄 Loading data...")

df = pd.read_csv("salesdaily.csv")

drug = "N02BE"   # You can change later

data = df[drug].values.reshape(-1,1)

# Scale data
scaler = MinMaxScaler()
data = scaler.fit_transform(data)

# Create sequences
X, y = [], []

for i in range(30, len(data)):
    X.append(data[i-30:i])
    y.append(data[i])

X, y = np.array(X), np.array(y)

print("🚀 Training LSTM...")

model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(30,1)))
model.add(LSTM(50))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=5, batch_size=32)

# Save model
model.save("lstm_model.h5")

print("✅ LSTM model saved (lstm_model.h5)")