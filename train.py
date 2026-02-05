import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("Starting the definitive model training process...")

# Load the dataset
try:
    df = pd.read_csv('breast_cancer_dataframe.csv')
    print("Successfully loaded breast_cancer_dataframe.csv")
except FileNotFoundError:
    print("Error: 'breast_cancer_dataframe.csv' not found.")
    exit()

# Select the 8 most impactful features
features = [
    'mean radius', 'mean texture', 'mean perimeter', 'mean area',
    'worst radius', 'worst texture', 'worst perimeter', 'worst area'
]
target = 'target'

X = df[features]
y = df[target]

print(f"Training model with 8 features: {features}")

# Split data BEFORE scaling
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# This scaler will be saved and used by the live application
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Encode the target variable
label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)

print("Training the enhanced Random Forest model on scaled data...")
# Train the model on the SCALED data
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train_scaled, y_train_encoded)
print("Model training complete.")

# Save the Model
with open('random_forest_model.pkl', 'wb') as f:
    pickle.dump(rf, f)
print("Model saved to random_forest_model.pkl")

# Save the Label Encoder
with open('label_encoder.pkl', 'wb') as le_file:
    pickle.dump(label_encoder, le_file)
print("Label encoder saved to label_encoder.pkl")

# Save the Scaler (CRUCIAL STEP)
with open('scaler.pkl', 'wb') as scaler_file:
    pickle.dump(scaler, scaler_file)
print("Scaler saved to scaler.pkl")

print("\nDefinitive training script finished. All components are ready for the web app!")