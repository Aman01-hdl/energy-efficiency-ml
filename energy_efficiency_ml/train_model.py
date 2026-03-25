import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load and prepare (same as before)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
df = pd.read_excel(url)
X = df[['X1','X2','X3','X4','X5','X6','X7','X8']]
y = df['Y1']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
# n_estimators=100 means we're building 100 decision trees
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)   # <-- this is where learning happens
print("Model trained!")

# Test the model on unseen data
predictions = model.predict(X_test)

# Measure how good it is
mae = mean_absolute_error(y_test, predictions)
r2  = r2_score(y_test, predictions)

print(f"Mean Absolute Error: {mae:.2f} kWh/m²")
print(f"R² Score: {r2:.4f}")
print("\nSample predictions vs actual:")
for i in range(5):
    print(f"  Predicted: {predictions[i]:.2f}  |  Actual: {y_test.iloc[i]:.2f}")
import joblib
joblib.dump(model, 'model.pkl')
print("Model saved as model.pkl")