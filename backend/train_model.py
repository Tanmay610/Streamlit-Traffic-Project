import numpy as np
import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier # give high accuracy & less overfitting.
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder  # converts text to numbers

# Load data
df = pd.read_csv('TrafficTwoMonth.csv')

# Encode day of the week
day_encoder = LabelEncoder()
df['Day_encoded'] = day_encoder.fit_transform(df['Day of the week'])

# Parse hour from Time
df['Hour'] = pd.to_datetime(df['Time'], format='%I:%M:%S %p').dt.hour

# Define is_peak (assuming peak hours 7-9 AM and 5-7 PM)
df['is_peak'] = ((df['Hour'] >= 7) & (df['Hour'] <= 9)) | ((df['Hour'] >= 17) & (df['Hour'] <= 19)).astype(int)

# Encode target
situation_map = {'heavy': 0, 'high': 1, 'low': 2, 'normal': 3}
df['Traffic_encoded'] = df['Traffic Situation'].map(situation_map)

# Features
features = ['Day_encoded', 'CarCount', 'BikeCount', 'BusCount', 'TruckCount', 'Total', 'Hour', 'is_peak']
X = df[features]
y = df['Traffic_encoded']

# Train model (simple, since data might be small)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
with open('traffic_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved.")