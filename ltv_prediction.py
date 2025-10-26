import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

# Load pre-trained model
model = joblib.load('rf_ltv_model.pkl')

# Load features for prediction
data = pd.read_csv('ltv_predictions.csv')
features = ['freq', 'aov', 'recency_days', 'lifetime_days']
pred = model.predict(data[features])
data['predicted_ltv'] = pred
data.to_csv('ltv_predictions_with_script.csv', index=False)
