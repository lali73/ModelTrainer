import pickle
import os

def check_model_config():
    model_path = "models/rf_ids_model.pkl"
    feature_path = "models/feature_list.pkl"

    if os.path.exists(feature_path):
        with open(feature_path, "rb") as f:
            features = pickle.load(f)
        print(f"✅ Feature List found! The AI expects this EXACT order:")
        for i, name in enumerate(features):
            print(f"   {i}: {name}")
    else:
        print("❌ Error: feature_list.pkl not found!")

    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        # Random Forest models in sklearn store the number of features they were trained on
        print(f"✅ Model found! It was trained on {model.n_features_in_} features.")
    else:
        print("❌ Error: model.pkl not found!")

if __name__ == "__main__":
    check_model_config()