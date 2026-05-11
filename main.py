import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import sys

print("Script started", flush=True)
print(f"Python version: {sys.version}", flush=True)

# Load dataset
print("Loading data...", flush=True)
data = pd.read_csv("train.csv")
print(f"Data loaded. Shape: {data.shape}", flush=True)

# Select features and target
X = data[['GrLivArea', 'BedroomAbvGr', 'FullBath']]
y = data['SalePrice']

# Handle missing values
X = X.fillna(X.mean())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict prices
predictions = model.predict(X_test)

# Evaluate model
mse = mean_squared_error(y_test, predictions)

print("Mean Squared Error:", mse)

# Predict custom house
sample_house = [[2000, 3, 2]]

predicted_price = model.predict(sample_house)

print("Predicted Price:", predicted_price[0])