import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# Step 1: Generate Mock Transaction Data
np.random.seed(42)
n_customers = 1000
n_transactions = 5000
customer_ids = np.random.choice(range(1, n_customers+1), size=n_transactions, replace=True)
dates = pd.date_range('2023-01-01', '2025-10-01', periods=n_transactions)
amounts = np.random.gamma(shape=2, scale=50, size=n_transactions).round(2)
transactions = pd.DataFrame({
    'customer_id': customer_ids,
    'transaction_date': np.random.choice(dates, n_transactions),
    'amount': amounts
})

# Step 2: Aggregate to Form Features per Customer
df = transactions.groupby('customer_id').agg({
    'amount': ['count', 'sum', 'mean'],
    'transaction_date': ['min', 'max']
})
df.columns = ['freq', 'total_spend', 'aov', 'first_purchase', 'last_purchase']
df['recency_days'] = (pd.to_datetime('2025-10-01') - df['last_purchase']).dt.days
# Optional: Customer lifetime
df['lifetime_days'] = (df['last_purchase'] - df['first_purchase']).dt.days

# LTV Simulation (target): Use a noisy version of total_spend
noise = np.random.normal(0, 100, size=len(df))
df['ltv'] = df['total_spend'] + noise

features = ['freq', 'aov', 'recency_days', 'lifetime_days']
X = df[features]
y = df['ltv']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=12)

# Step 3: Model Training (Random Forest)
model = RandomForestRegressor(n_estimators=100, random_state=12)
model.fit(X_train, y_train)

# Step 4: Validation
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

# Step 5: Segmentation
pred_all = model.predict(X)
df['predicted_ltv'] = pred_all

bucket_labels = ['Bronze', 'Silver', 'Gold', 'Platinum']
df['segment'] = pd.qcut(df['predicted_ltv'], q=4, labels=bucket_labels)

# Step 6: Save Files
notebook_instructions = """
# Customer Lifetime Value (LTV) Prediction Example\n
This notebook demonstrates data simulation, feature engineering, training Random Forest for LTV regression, evaluating, segmenting, and exporting results.
"""
df_out = df.reset_index()[['customer_id', 'freq', 'aov', 'recency_days', 'lifetime_days', 'predicted_ltv', 'segment']]
df_out.to_csv('ltv_predictions.csv', index=False)
joblib.dump(model, 'rf_ltv_model.pkl')

# Feature importance plot
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(6,4))
plt.title('Feature Importances')
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(range(X.shape[1]), [features[i] for i in indices])
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()

# Error plot
plt.figure(figsize=(6, 4))
plt.scatter(y_test, preds, alpha=0.5)
plt.xlabel('Actual LTV')
plt.ylabel('Predicted LTV')
plt.title('Actual vs Predicted LTV')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.tight_layout()
plt.savefig('actual_vs_pred.png')
plt.close()

with open('README.md', 'w') as f:
    f.write('# LTV Prediction Demo\n')
    f.write('## Files:\n')
    f.write('- ltv_predictions.csv: Predictions and segments by customer\n')
    f.write('- rf_ltv_model.pkl: Trained Random Forest model\n')
    f.write('- feature_importance.png: Feature importance plot\n')
    f.write('- actual_vs_pred.png: Prediction error plot\n')
    f.write('- This README\n')
    f.write('\n## Example Features:\n')
    f.write(str(df_out.head()))
    f.write('\n\nModel MAE: {:.2f}\nRMSE: {:.2f}\n'.format(mae, rmse))
    f.write('\n---\nGenerated synthetic data for illustration. Replace `transactions` dataframe with your real data.')

# Create a Python script version
with open('ltv_prediction.py', 'w') as pyf:
    pyf.write("""import pandas as pd\nimport joblib\nfrom sklearn.ensemble import RandomForestRegressor\n\n# Load pre-trained model\nmodel = joblib.load('rf_ltv_model.pkl')\n\n# Load features for prediction\ndata = pd.read_csv('ltv_predictions.csv')\nfeatures = ['freq', 'aov', 'recency_days', 'lifetime_days']\npred = model.predict(data[features])\ndata['predicted_ltv'] = pred\ndata.to_csv('ltv_predictions_with_script.csv', index=False)\n""")

# Archive outputs
import zipfile
with zipfile.ZipFile('ltv_project.zip', 'w') as zipf:
    files = ['ltv_predictions.csv', 'rf_ltv_model.pkl', 'feature_importance.png', 'actual_vs_pred.png', 'README.md', 'ltv_prediction.py']
    for f in files:
        zipf.write(f)    

'Project ZIP ready.'
