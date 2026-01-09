import joblib
from sklearn.model_selection import train_test_split
from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import get_model

df = load_data("data/raw/churn.csv")

X, y, scaler = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = get_model()
model.fit(X_train, y_train)

joblib.dump(model, "models/churn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("✅ Model trained and saved")
