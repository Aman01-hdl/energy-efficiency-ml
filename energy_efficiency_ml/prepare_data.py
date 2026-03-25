import pandas as pd
from sklearn.model_selection import train_test_split

# Load data
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"
df = pd.read_excel(url)

# We'll predict Y1 (Heating Load)
# X = inputs (what the model sees), y = output (what it predicts)
X = df[['X1','X2','X3','X4','X5','X6','X7','X8']]
y = df['Y1']

# Split: 80% for training, 20% for testing
# random_state=42 just means results are reproducible
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples: ", len(X_test))
print("\nSample input row:")
print(X_train.iloc[0])
