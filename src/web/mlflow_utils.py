import os
from pathlib import Path
import mlflow
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "AdaptiveGB_HPC")

def load_latest_model():
    """MLflow, local joblib or demo model loading"""
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

        exp = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT)
        if exp is None:
            raise RuntimeError(f"Experiment '{MLFLOW_EXPERIMENT}' not found")

        client = mlflow.tracking.MlflowClient()
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=1
        )
        if not runs:
            raise RuntimeError("No runs found in MLflow")

        run_id = runs[0].info.run_id

        artifacts = client.list_artifacts(run_id)
        artifact_names = [a.path for a in artifacts]
        
        # Check if artifacts exist and handle empty list
        if not artifact_names:
            raise RuntimeError("No artifacts found in MLflow run")
            
        artifact_path = "model" if "model" in artifact_names else artifact_names[0]

        model_uri = f"runs:/{run_id}/{artifact_path}"
        model = mlflow.sklearn.load_model(model_uri)
        metrics = runs[0].data.metrics
        params = runs[0].data.params

        return model, metrics, params, run_id

    except Exception as e:
        print(f"⚠️ MLflow loading failed: {e}")
        
        # Try to load the model from the corrupted MLflow structure first
        try:
            model_path = Path(__file__).parent.parent.parent / "mlruns/1/models/m-e15c6d9affc6488b9ba5da2fdb2718fd/artifacts"
            if model_path.exists():
                # Try to load directly from the MLflow model artifacts
                import cloudpickle
                model_pkl_path = model_path / "model.pkl"
                if model_pkl_path.exists():
                    with open(model_pkl_path, 'rb') as f:
                        model = cloudpickle.load(f)
                    print("✅ Successfully loaded model from MLflow artifacts directory")
                    
                    # Return with some basic metadata
                    metrics = {
                        "model_source": "MLflow artifacts (direct load)",
                        "run_id": "13056ed51bfb40398696f68eca2cb568"
                    }
                    params = {
                        "model_type": "AdaptiveGBModel (from MLflow)",
                        "source": "mlflow_artifacts_direct"
                    }
                    return model, metrics, params, "13056ed51bfb40398696f68eca2cb568"
                else:
                    raise FileNotFoundError("Model.pkl not found in artifacts")
            else:
                raise FileNotFoundError("MLflow artifacts directory not found")
                
        except Exception as mlflow_recovery_error:
            print(f"MLflow recovery failed ({mlflow_recovery_error}), trying local joblib...")
            
            # Try to load the local joblib model
            model_path = Path(__file__).parent.parent.parent / "adaptive_gb_trained.joblib"
            try:
                if model_path.exists():
                    model = joblib.load(model_path)
                    print("✅ Successfully loaded local joblib model")
                    return model, {"source": "local_joblib"}, {"model_type": "AdaptiveGBModel"}, "local_joblib"
                else:
                    raise FileNotFoundError("Local model file not found")
            except Exception as joblib_error:
                print(f"Local joblib model failed to load ({joblib_error}), creating demo model...")
                
                # Create a simple demo model using sklearn
                
                data = fetch_california_housing()
                X, y = data.data[:1000], data.target[:1000]
                model = RandomForestRegressor(n_estimators=10, random_state=42)
                model.fit(X, y)
                print("✅ Successfully loaded demo RandomForest model")
                return model, {"source": "demo"}, {"model_type": "RandomForestRegressor"}, "demo"

def get_sample_data():
    """Generate sample data using synthetic regression dataset"""
    
    # Generate synthetic regression data (same as training)
    from sklearn.datasets import make_regression
    
    X, y = make_regression(
        n_samples=100000,      # 100k samples
        n_features=50,         # 50 features
        n_informative=30,      # 30 informative features
        noise=10,            # noise level
        random_state=42
    )
    
    # Use a subset for visualization (first 1000 samples)
    X_sample = X[:1000]
    y_sample = y[:1000]
    
    return X_sample, y_sample

