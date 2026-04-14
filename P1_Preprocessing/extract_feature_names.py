import joblib

bundle = joblib.load("scaler_persistence.pkl")

feature_names = bundle["network_features"]

print("Frozen network feature count:", len(feature_names))

joblib.dump(feature_names, "feature_names.pkl")

