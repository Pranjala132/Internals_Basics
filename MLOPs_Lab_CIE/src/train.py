"""
Model training script for MLOps lab
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import json
from datetime import datetime

def train_model(data_path, model_path):
    """Train a random forest classifier"""
    # Load data
    df = pd.read_csv(data_path)
    
    X = df[['feature1', 'feature2']]
    y = df['target']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model trained successfully!")
    print(f"Train score: {train_score:.4f}")
    print(f"Test score: {test_score:.4f}")
    
    return model

if __name__ == "__main__":
    train_model("data/training_data.csv", "models/best_model.pkl")
