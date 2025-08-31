"""
Unit tests for MLflow utilities module.
Tests model loading, fallback mechanisms, and sample data generation.
"""

import pytest
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import joblib
import numpy as np

# Import the module to test
from src.web.mlflow_utils import load_latest_model, get_sample_data, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT


class TestMLflowUtils:
    """Test MLflow utilities functionality."""
    
    def test_get_sample_data_basic(self):
        """Test basic sample data generation."""
        X, y = get_sample_data()
        
        assert X.shape == (1000, 50)
        assert y.shape == (1000,)
        assert isinstance(X, np.ndarray)
        assert isinstance(y, np.ndarray)
    
    def test_get_sample_data_shape(self):
        """Test sample data has correct shape."""
        X, y = get_sample_data()
        
        assert X.shape[0] == 1000  # 1000 samples
        assert X.shape[1] == 50     # 50 features
        assert y.shape[0] == 1000   # 1000 targets
    
    def test_get_sample_data_consistency(self):
        """Test sample data consistency across calls."""
        X1, y1 = get_sample_data()
        X2, y2 = get_sample_data()
        
        # Data should be consistent due to fixed random state
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
    
    def test_get_sample_data_types(self):
        """Test sample data types."""
        X, y = get_sample_data()
        
        assert X.dtype in [np.float32, np.float64]
        assert y.dtype in [np.float32, np.float64]
    
    def test_load_latest_model_mlflow_success(self):
        """Test successful MLflow model loading."""
        # Mock MLflow components
        mock_experiment = Mock()
        mock_experiment.experiment_id = "test_exp_id"
        
        mock_run = Mock()
        mock_run.info.run_id = "test_run_id"
        mock_run.data.metrics = {"train_mse": 0.1, "val_mse": 0.15}
        mock_run.data.params = {"n_estimators": "100", "max_depth": "3"}
        
        mock_artifact = Mock()
        mock_artifact.path = "model"
        
        mock_client = Mock()
        mock_client.search_runs.return_value = [mock_run]
        mock_client.list_artifacts.return_value = [mock_artifact]
        
        mock_model = Mock()
        
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.return_value = mock_experiment
            mock_mlflow.tracking.MlflowClient.return_value = mock_client
            mock_mlflow.sklearn.load_model.return_value = mock_model
            
            model, metrics, params, run_id = load_latest_model()
            
            assert model == mock_model
            assert metrics == {"train_mse": 0.1, "val_mse": 0.15}
            assert params == {"n_estimators": "100", "max_depth": "3"}
            assert run_id == "test_run_id"
    
    def test_load_latest_model_mlflow_fallback(self):
        """Test MLflow fallback when experiment not found."""
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.return_value = None
            
            # Should fall back to local joblib or demo model
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_path.return_value.parent.parent.parent = Path("/fake/path")
                
                model, metrics, params, run_id = load_latest_model()
                
                # Should get demo model
                assert "source" in metrics
                assert "model_type" in params
    
    def test_load_latest_model_demo_fallback(self):
        """Test fallback to demo model when MLflow and local loading fail."""
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.side_effect = Exception("MLflow error")
            
            # Mock all fallback paths to fail
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_path.return_value.parent.parent.parent = Path("/fake/path")
                
                model, metrics, params, run_id = load_latest_model()
                
                # Should get demo model
                assert metrics["source"] == "demo"
                assert "RandomForestRegressor" in str(params["model_type"])
    
    def test_load_latest_model_mlflow_artifacts_direct(self):
        """Test direct loading from MLflow artifacts directory."""
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.side_effect = Exception("MLflow error")
            
            # Mock MLflow artifacts directory exists
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_mlflow_dir = Mock()
                mock_mlflow_dir.exists.return_value = True
                # Mock the path operations properly
                mock_mlflow_dir.__truediv__ = Mock(return_value=mock_mlflow_dir)
                
                mock_path.return_value.parent.parent.parent = mock_mlflow_dir
                
                # Mock cloudpickle loading
                mock_model = Mock()
                with patch('builtins.open', create=True) as mock_open:
                    mock_open.return_value.__enter__.return_value = Mock()
                    
                    # Mock cloudpickle at the module level since it's imported inside the function
                    with patch('builtins.__import__') as mock_import:
                        mock_cloudpickle = Mock()
                        mock_cloudpickle.load.return_value = mock_model
                        mock_import.return_value = mock_cloudpickle
                        
                        model, metrics, params, run_id = load_latest_model()
                        
                        assert model == mock_model
                        assert "mlflow_artifacts_direct" in params["source"]
    
    def test_load_latest_model_error_handling(self):
        """Test error handling during model loading."""
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.side_effect = Exception("MLflow error")
            
            # Mock all fallback paths to fail
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_path.return_value.parent.parent.parent = Path("/fake/path")
                
                # Should still return demo model
                model, metrics, params, run_id = load_latest_model()
                
                assert "source" in metrics
                assert "model_type" in params
    
    def test_mlflow_tracking_uri_environment(self):
        """Test MLflow tracking URI environment variable."""
        assert MLFLOW_TRACKING_URI == "file:./mlruns"
        
        # Note: Environment variables are read at module import time
        # So we can't easily test dynamic changes in unit tests
        # This test verifies the default value is correct
        assert MLFLOW_TRACKING_URI == "file:./mlruns"
    
    def test_mlflow_experiment_environment(self):
        """Test MLflow experiment environment variable."""
        assert MLFLOW_EXPERIMENT == "AdaptiveGB_HPC"
        
        # Note: Environment variables are read at module import time
        # So we can't easily test dynamic changes in unit tests
        # This test verifies the default value is correct
        assert MLFLOW_EXPERIMENT == "AdaptiveGB_HPC"


class TestMLflowUtilsIntegration:
    """Integration tests for MLflow utilities."""
    
    def test_end_to_end_model_loading(self):
        """Test end-to-end model loading workflow."""
        # This test verifies the complete fallback chain
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.side_effect = Exception("MLflow error")
            
            # Mock all fallback paths to fail
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_path.return_value.parent.parent.parent = Path("/fake/path")
                
                model, metrics, params, run_id = load_latest_model()
                
                # Should get demo model with basic structure
                assert "source" in metrics
                assert "model_type" in params
                assert hasattr(model, 'predict')
    
    def test_model_persistence_and_loading(self, tmp_path):
        """Test model persistence and loading workflow."""
        # Create a simple model and save it
        from sklearn.ensemble import RandomForestRegressor
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        X = np.random.randn(100, 5)
        y = np.random.randn(100)
        model.fit(X, y)
        
        # Save model with the exact filename expected by the fallback logic
        model_path = tmp_path / "adaptive_gb_trained.joblib"
        joblib.dump(model, model_path)
        
        # Mock MLflow to fail and point to our saved model
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.side_effect = Exception("MLflow error")
            
            # Mock path to point to our test model
            with patch('src.web.mlflow_utils.Path') as mock_path:
                mock_path.return_value.parent.parent.parent = tmp_path
                
                loaded_model, metrics, params, run_id = load_latest_model()
                
                # Should load our saved model
                assert isinstance(loaded_model, RandomForestRegressor)
                assert metrics["source"] == "local_joblib"
                assert "model_type" in params
                
                # Test prediction consistency
                # Use the same number of features as the training data
                X_test = np.random.randn(10, 5)
                original_pred = model.predict(X_test)
                loaded_pred = loaded_model.predict(X_test)
                
                np.testing.assert_array_almost_equal(original_pred, loaded_pred)


class TestMLflowUtilsEdgeCases:
    """Test edge cases and error scenarios."""
    
    def test_empty_artifacts_list(self):
        """Test handling of empty artifacts list."""
        mock_experiment = Mock()
        mock_experiment.experiment_id = "test_exp_id"
        
        mock_run = Mock()
        mock_run.info.run_id = "test_run_id"
        mock_run.data.metrics = {}
        mock_run.data.params = {}
        
        mock_client = Mock()
        mock_client.search_runs.return_value = [mock_run]
        mock_client.list_artifacts.return_value = []  # Empty artifacts
        
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.return_value = mock_experiment
            mock_mlflow.tracking.MlflowClient.return_value = mock_client
            
            # Should fall back to demo model
            model, metrics, params, run_id = load_latest_model()
            assert "source" in metrics
    
    def test_no_runs_found(self):
        """Test handling when no runs are found."""
        mock_experiment = Mock()
        mock_experiment.experiment_id = "test_exp_id"
        
        mock_client = Mock()
        mock_client.search_runs.return_value = []  # No runs
        
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.return_value = mock_experiment
            mock_mlflow.tracking.MlflowClient.return_value = mock_client
            
            # Should fall back to demo model
            model, metrics, params, run_id = load_latest_model()
            assert "source" in metrics
    
    def test_mlflow_model_loading_failure(self):
        """Test handling when MLflow model loading fails."""
        mock_experiment = Mock()
        mock_experiment.experiment_id = "test_exp_id"
        
        mock_run = Mock()
        mock_run.info.run_id = "test_run_id"
        mock_run.data.metrics = {}
        mock_run.data.params = {}
        
        mock_artifact = Mock()
        mock_artifact.path = "model"
        
        mock_client = Mock()
        mock_client.search_runs.return_value = [mock_run]
        mock_client.list_artifacts.return_value = [mock_artifact]
        
        with patch('src.web.mlflow_utils.mlflow') as mock_mlflow:
            mock_mlflow.set_tracking_uri.return_value = None
            mock_mlflow.get_experiment_by_name.return_value = mock_experiment
            mock_mlflow.tracking.MlflowClient.return_value = mock_client
            mock_mlflow.sklearn.load_model.side_effect = Exception("Model loading failed")
            
            # Should fall back to demo model
            model, metrics, params, run_id = load_latest_model()
            assert "source" in metrics
    
    def test_sample_data_edge_cases(self):
        """Test sample data generation edge cases."""
        # Test that data is always the same with fixed random state
        X1, y1 = get_sample_data()
        X2, y2 = get_sample_data()
        
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)
        
        # Test data properties
        assert X1.shape == (1000, 50)
        assert y1.shape == (1000,)
        assert not np.isnan(X1).any()
        assert not np.isnan(y1).any()
        assert not np.isinf(X1).any()
        assert not np.isinf(y1).any()
