"""
Pytest configuration and common fixtures for AdaptiveGB HPC project tests.
"""
import pytest
import numpy as np
import tempfile
import os
import mlflow
from pathlib import Path

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

@pytest.fixture(scope="session")
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)
    X = np.random.rand(1000, 10)
    y = np.random.rand(1000)
    return X, y

@pytest.fixture(scope="session")
def large_sample_data():
    """Generate larger sample data for performance testing."""
    np.random.seed(42)
    X = np.random.rand(10000, 20)
    y = np.random.rand(10000)
    return X, y

@pytest.fixture(scope="session")
def california_housing_data():
    """Generate California housing dataset for testing."""
    try:
        from sklearn.datasets import fetch_california_housing
        data = fetch_california_housing()
        X, y = data.data[:1000], data.target[:1000]  # Use subset for testing
        return X, y
    except ImportError:
        # Fallback to synthetic data if sklearn not available
        np.random.seed(42)
        X = np.random.rand(1000, 8)
        y = np.random.rand(1000)
        return X, y

@pytest.fixture(scope="session")
def temp_mlflow_dir():
    """Create temporary MLflow directory for testing."""
    temp_dir = tempfile.mkdtemp()
    original_uri = mlflow.get_tracking_uri()
    
    # Set temporary MLflow URI
    mlflow.set_tracking_uri(f"file:{temp_dir}")
    
    yield temp_dir
    
    # Cleanup
    mlflow.set_tracking_uri(original_uri)
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture(scope="function")
def clean_mlflow():
    """Clean MLflow state before each test."""
    # Clear any existing experiments
    try:
        client = mlflow.tracking.MlflowClient()
        experiments = client.list_experiments()
        for exp in experiments:
            if exp.name != "Default":
                client.delete_experiment(exp.experiment_id)
    except:
        pass
    
    # Reset experiment
    mlflow.set_experiment("test_experiment")

@pytest.fixture(scope="session")
def mock_dask_client():
    """Mock Dask client for testing distributed functionality."""
    class MockDaskClient:
        def submit(self, func, *args, **kwargs):
            class MockFuture:
                def __init__(self, result):
                    self._result = result
                
                def result(self):
                    return self._result
            return MockFuture(func(*args, **kwargs))
        
        def gather(self, futures):
            return [f._result for f in futures]
        
        def wait(self, futures):
            pass
    
    return MockDaskClient()

@pytest.fixture(scope="session")
def test_configs():
    """Test configurations for model comparison."""
    return [
        {
            "n_estimators": 10,
            "learning_rate": 0.1,
            "max_depth": 3,
            "subsample": 0.8,
            "early_stopping": 5
        },
        {
            "n_estimators": 20,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.9,
            "early_stopping": 3
        }
    ]
