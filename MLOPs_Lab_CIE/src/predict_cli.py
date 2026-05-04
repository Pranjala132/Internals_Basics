"""
CLI for making predictions with the trained model
"""
import pickle
import pandas as pd
import argparse

def load_model(model_path):
    """Load trained model from pickle file"""
    with open(model_path, 'rb') as f:
        return pickle.load(f)

def predict(model_path, data_path):
    """Make predictions on new data"""
    model = load_model(model_path)
    df = pd.read_csv(data_path)
    
    X = df[['feature1', 'feature2']]
    predictions = model.predict(X)
    
    print("Predictions:")
    for idx, pred in enumerate(predictions):
        print(f"Sample {idx}: {pred}")
    
    return predictions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make predictions with trained model")
    parser.add_argument("--model", default="models/best_model.pkl", help="Path to model")
    parser.add_argument("--data", default="data/new_data.csv", help="Path to data")
    args = parser.parse_args()
    
    predict(args.model, args.data)
