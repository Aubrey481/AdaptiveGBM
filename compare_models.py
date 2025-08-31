#!/usr/bin/env python3
"""
Script to compare Standard GBM vs AdaptiveGB models
"""

import subprocess
import sys
import os

def run_comparison(n_estimators=100, learning_rate=0.1, max_depth=4, subsample=0.7, backend="sklearn", use_gpu=False):
    """Run both models for comparison"""
    
    print("🚀 Starting Model Comparison")
    print("=" * 60)
    print(f"Parameters: n_estimators={n_estimators}, learning_rate={learning_rate}")
    print(f"           max_depth={max_depth}, subsample={subsample}")
    print(f"           backend={backend}, use_gpu={use_gpu}")
    print("=" * 60)
    
    # Run Standard GBM
    print("\n📊 Training Standard GBM (fixed learning rate)...")
    print("-" * 40)
    try:
        cmd = [
            sys.executable, "train.py",
            "--standard-gbm",
            "--backend", backend,
            "--n-estimators", str(n_estimators),
            "--learning-rate", str(learning_rate),
            "--max-depth", str(max_depth),
            "--subsample", str(subsample)
        ]
        if use_gpu:
            cmd.append("--use-gpu")
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ Standard GBM failed: {e}")
        print(f"Error output: {e.stderr}")
        return
    
    # Run AdaptiveGB
    print("\n📊 Training AdaptiveGB (adaptive learning rate)...")
    print("-" * 40)
    try:
        cmd = [
            sys.executable, "train.py",
            "--backend", backend,
            "--n-estimators", str(n_estimators),
            "--learning-rate", str(learning_rate),
            "--max-depth", str(max_depth),
            "--subsample", str(subsample)
        ]
        if use_gpu:
            cmd.append("--use-gpu")
        
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"❌ AdaptiveGB failed: {e}")
        print(f"Error output: {e.stderr}")
        return
    
    print("\n✅ Comparison complete! Check MLflow UI for detailed results.")
    print("🌐 MLflow UI: http://localhost:5001")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare Standard GBM vs AdaptiveGB models")
    parser.add_argument("--n-estimators", type=int, default=100,
                       help="Number of estimators (default: 100)")
    parser.add_argument("--learning-rate", type=float, default=0.1,
                       help="Learning rate (default: 0.1)")
    parser.add_argument("--max-depth", type=int, default=4,
                       help="Maximum depth of trees (default: 4)")
    parser.add_argument("--subsample", type=float, default=0.7,
                       help="Subsample ratio (default: 0.7)")
    parser.add_argument("--backend", default="sklearn", choices=["sklearn", "lightgbm"],
                       help="Backend for both models (default: sklearn)")
    parser.add_argument("--use-gpu", action="store_true",
                       help="Use GPU acceleration (LightGBM backend only)")
    
    args = parser.parse_args()
    
    # Ensure we're in the right directory
    if not os.path.exists("train.py"):
        print("❌ Error: train.py not found. Please run this script from the project root directory.")
        sys.exit(1)
    
    run_comparison(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        backend=args.backend,
        use_gpu=args.use_gpu
    )
