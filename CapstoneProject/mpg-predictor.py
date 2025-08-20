#Load Packages
import os
import pickle
import argparse
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

import mlflow
from mlflow.models import infer_signature


#Load Data
def load_data(data_path):
    df = pd.read_csv(data_path)
    df['horsepower'] = df['horsepower'].replace('?', np.nan).astype(float)
    df.dropna(inplace=True)
    df.drop('car name', axis=1, inplace=True)
    X = df.drop(columns=['mpg'])
    y = df['mpg']
    return X, y


#Split Data
def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


#Scaling Data
def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    return X_train_scaled, X_test_scaled, scaler


#Training and Evaluating the model
def train_and_evaluate(model, X_train, X_test, y_train, y_test):
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        results[name] = {'model': model, 'rmse': rmse, 'mae': mae}
    return results
    

#Selecting best model
def select_best_model(results):
    best_name = min(results, key=lambda n: results[n]['rmse'])
    return best_name, results[best_name]


#Log the model to mlflow
def log_best_model_to_mlflow(best_model_info, model_name, X_train, tracking_uri, experiment_name):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    with mlflow.start_run(run_name=f"BestModel_{model_name}") as run:
        mlflow.log_param("model_type", model_name)
        mlflow.log_metric("rmse", best_model_info['rmse'])
        mlflow.log_metric("mae", best_model_info['mae'])
        
        signature = infer_signature(X_train, best_model_info['model'].predict(X_train))
        
        mlflow.sklearn.log_model(
            sk_model=best_model_info['model'],
            artifact_path="best_model",
            signature=signature,
            input_example=X_train.iloc[:1],
            registered_model_name="MPG_Estimator"
        )
        
        print(f"Logged and registered best model \"{model_name}\" in MLflow with run ID: {run.info.run_id}")
        return run.info.run_id
        

#Saving and Logging the artifact
def save_and_log_artifact(model, filename):
    with open(filename, 'wb') as f_out:
        pickle.dump(model, f_out)
    with mlflow.start_run(run_name="Artifact_Logging"):
        mlflow.log_artifact(filename)
        print(f"Saved and logged artifact: {filename}")

        
#Arguments (Optional)
def parse_args():
    parser = argparse.ArgumentParser(description = "Train a MPG prediction model.")
    parser.add_argument('--data-path', required=True, help='auto-mpg.csv')
    parser.add_argument('--model-output', default='lr_model.bin', help='Filename for the saved model')
    parser.add_argument('--tracking-uri', default='http://localhost:5000', help='MLflow tracking URI')
    parser.add_argument('--experiment-name', default='FareEstimationExperiment', help='MLflow experiment name')
    return parser.parse_args()


#main()
def main():
    args = parse_args()
    
    print("Loading data...")
    X, y = load_data(args.data_path)
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    print("Normalizing Features....")
    X_train_scaled, X_test_scaled, scaler = scale_data(X_train, X_test)
    
    models = {
        "LinearRegression": LinearRegression(),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=100),
        "RandomForestRegressor": RandomForestRegressor(max_depth=10, random_state=42),
        "SVR": SVR(C=10, epsilon=0.01),
        "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=10, random_state=42),
    }

    print("Training and Evaluating model...")
    results = train_and_evaluate(models, X_train_scaled, X_test_scaled, y_train, y_test)
    
    print("Selecting best model...")
    best_name, best_info = select_best_model(results)
    
    print(f"Best model: {best_name} (RMSE={best_info['rmse']:.4f}, MAE={best_info['mae']:.4f})")    
    
    print("Logging model to MLflow...")
    run_id = log_best_model_to_mlflow(best_info, best_name, X_train_scaled, args.tracking_uri, args.experiment_name)
    
    print(f"Saving and logging artifact to {args.model_output}...")
    save_and_log_artifact(best_info['model'], args.model_output)
    
    print("Training complete!")
    
if __name__ = '__main__':
    main()