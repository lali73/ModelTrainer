import pickle
import pandas as pd

def test_on_new_data(csv_path):
    # Load Model
    with open("models/rf_ids_model.pkl", "rb") as f:
        model = pickle.load(f)
    
    # Load Test Data
    df = pd.read_csv(csv_path)
    X = df.drop(columns=['Label'])
    
    # Predict
    preds = model.predict(X)
    print(f"Results for {csv_path}:")
    print(f"Total Flows: {len(preds)}")
    print(f"Attacks Detected: {sum(preds)}")

if __name__ == "__main__":
    # Test it against your master dataset to see accuracy
    test_on_new_data("data/master_dataset.csv")