import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

print("--- AI Real-World Predictor Initialized ---")

# 1. Load the real CSV data (Yapay zeka gerçek dosyayı okuyor)
column_names = ["date", "workout_type", "weight"]
data = pd.read_csv("workout_log.csv", names=column_names)

# Convert weights to numbers
data["weight"] = pd.to_numeric(data["weight"])

# Create a day counter (1, 2, 3...) based on rows for the AI math
data["day_index"] = range(1, len(data) + 1)

# 2. Prepare data for Machine Learning
# X needs to be a 2D array, Y is a 1D array
X = data[["day_index"]].values
y = data["weight"].values

print(f"Training model with {len(data)} actual training sessions...")

# 3. Train the Model
model = LinearRegression()
model.fit(X, y)

print("AI Training complete using actual history!")
print("--------------------------------------------------")

# 4. Predict the next session
next_day = np.array([[len(data) + 1]])
predicted_weight = model.predict(next_day)

print(f"🔮 Real AI Prediction for your NEXT session: You should try {predicted_weight[0]:.2f} kg!")
print("--------------------------------------------------")