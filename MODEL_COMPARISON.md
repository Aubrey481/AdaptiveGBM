# Model Comparison: Standard GBM vs AdaptiveGB

This document explains how to compare the performance of standard Gradient Boosting Machine (GBM) with the adaptive version (AdaptiveGB).

## Key Differences

### Standard GBM
- **Learning Rate**: Fixed at the specified value (e.g., 0.1)
- **No Adaptive Scheduling**: Learning rate remains constant throughout training
- **Implementation**: Can use either scikit-learn's `GradientBoostingRegressor` or LightGBM's `LGBMRegressor`
- **Backend Options**: 
  - `sklearn`: Traditional scikit-learn implementation
  - `lightgbm`: Faster LightGBM implementation with optional GPU support

### AdaptiveGB
- **Learning Rate**: Starts at specified value, then adaptively decreases
- **Adaptive Scheduling**: Learning rate follows formula: `lr * (0.95 ** (iteration // 10))`
- **Implementation**: Custom implementation with early stopping and parallel prediction

## Usage Examples

### 1. Train Standard GBM Only
```bash
# Train standard GBM with fixed learning rate 0.1 (sklearn backend)
python train.py --standard-gbm --n-estimators 200 --learning-rate 0.1

# Train standard GBM with LightGBM backend
python train.py --standard-gbm --backend lightgbm --n-estimators 200 --learning-rate 0.1

# Train with custom parameters and LightGBM backend
python train.py --standard-gbm --backend lightgbm --n-estimators 100 --learning-rate 0.05 --max-depth 6

# Train with GPU acceleration (LightGBM only)
python train.py --standard-gbm --backend lightgbm --use-gpu --n-estimators 200 --learning-rate 0.1
```

### 2. Train AdaptiveGB Only (Default)
```bash
# Train AdaptiveGB with adaptive learning rate starting at 0.1
python train.py --n-estimators 200 --learning-rate 0.1

# Train with LightGBM backend
python train.py --backend lightgbm --n-estimators 200 --learning-rate 0.1

# Train with GPU acceleration
python train.py --backend lightgbm --use-gpu --n-estimators 200 --learning-rate 0.1
```

### 3. Quick Comparison (Recommended)
```bash
# Compare both models with default parameters (sklearn backend)
python compare_models.py

# Compare with LightGBM backend
python compare_models.py --backend lightgbm

# Compare with custom parameters and LightGBM backend
python compare_models.py --backend lightgbm --n-estimators 150 --learning-rate 0.15 --max-depth 5

# Quick comparison with fewer estimators and LightGBM
python compare_models.py --backend lightgbm --n-estimators 50

# Compare with GPU acceleration (LightGBM only)
python compare_models.py --backend lightgbm --use-gpu --n-estimators 100
```

## Dataset Information

The project now uses a large-scale synthetic regression dataset:
- **Samples**: 100,000
- **Features**: 50 (30 informative, 20 noise)
- **Noise Level**: 0.3
- **Complexity**: High-dimensional with controlled noise for realistic ML challenges

## Expected Results

### Learning Rate Behavior
- **Standard GBM**: Learning rate stays at 0.1 throughout all iterations
- **AdaptiveGB**: Learning rate starts at 0.1, then decreases:
  - Iterations 0-9: 0.1
  - Iterations 10-19: 0.095
  - Iterations 20-29: 0.09025
  - And so on...

### Performance Comparison
- **Standard GBM**: May converge faster initially but could overfit on high-dimensional data
- **AdaptiveGB**: More stable convergence, better generalization due to decreasing learning rate
- **Large Dataset**: With 100k samples, expect longer training times but more robust model evaluation

## MLflow Tracking

Both models are automatically logged to MLflow with:
- **Parameters**: All hyperparameters including `model_type`
- **Metrics**: MSE scores for comparison
- **Models**: Saved models for later use
- **Artifacts**: Complete training history

## View Results

1. **MLflow UI**: http://localhost:5001
2. **Command Line**: Use the comparison script output
3. **Web Dashboard**: http://localhost:8000/dash/ (if running)

## Example Output

```
🚀 Starting Model Comparison
============================================================
Parameters: n_estimators=100, learning_rate=0.1
           max_depth=4, subsample=0.7
============================================================

📊 Training Standard GBM (fixed learning rate)...
----------------------------------------
Training Standard GBM (fixed learning rate: 0.1)
Training done. MSE: 0.2680
Model type: standard_gbm
Standard GBM with fixed learning rate: 0.1

📊 Training AdaptiveGB (adaptive learning rate)...
----------------------------------------
Training AdaptiveGB (adaptive learning rate starting at: 0.1)
Training done. MSE: 0.3536
Model type: adaptive_gb
AdaptiveGB with adaptive learning rate starting at: 0.1

✅ Comparison complete! Check MLflow UI for detailed results.
🌐 MLflow UI: http://localhost:5001
```

## Performance Considerations

### Dataset Size Impact
- **100k samples**: More robust evaluation but longer training times
- **50 features**: High-dimensional space challenges both models
- **Noise level 0.3**: Realistic ML scenario with moderate noise

### Training Time Estimates
- **Standard GBM**: Faster training, especially with LightGBM backend
- **AdaptiveGB**: Slightly slower due to adaptive calculations
- **Backend choice**: LightGBM typically 2-5x faster than sklearn

## Tips for Best Comparison

1. **Use same parameters** for fair comparison
2. **Run multiple times** to account for randomness
3. **Check MLflow UI** for detailed metrics and artifacts
4. **Compare convergence** patterns in the learning curves
5. **Test different learning rates** to see adaptive benefits
6. **Consider dataset size** - use smaller n_estimators for quick tests
7. **Use LightGBM backend** for faster training on large datasets
