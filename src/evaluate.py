from sklearn.metrics import accuracy_score, classification_report
import joblib

model = joblib.load("models/churn_model.pkl")

def evaluate(X_test, y_test):
    preds = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))
