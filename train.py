import mlflow
import mlflow.sklearn
import os
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
from src.models.adaptive_gb import AdaptiveGBModel
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import argparse

# Test configurations for different scenarios
test_configs = [
    {
        "n_estimators": 500,        # 增加迭代次数
        "learning_rate": 0.05,        # FIXED: 提高学习率 (was 0.05)
        "max_depth": 8,            # 增加模型复杂度
        "subsample": 0.8,          # 提高子采样比例
        "early_stopping": 10,      # FIXED: 减少early stopping rounds
    },
    #{
     #   "n_estimators": 300,        # 减少迭代次数，更快收敛
   #     "learning_rate": 0.1,       # 更高学习率，更快收敛
   #     "max_depth": 5,             # 稍微减少深度，防止过拟合
   #     "subsample": 0.9,           # 提高子采样，更稳定
   #     "early_stopping": 10,       # 减少early stopping rounds
    #}
]

def main(args):
    # 设置 MLflow Server 地址
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "AdaptiveGB_HPC"))

    # Generate large-scale synthetic regression data
    from sklearn.datasets import make_regression
    
    X, y = make_regression(
        n_samples=100000,      # 100k samples
        n_features=50,         # 50 features
        n_informative=30,      # 30 informative features
        noise=0.3,            # noise level
        random_state=42
    )

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} samples, Validation set: {X_val.shape[0]} samples")

    # If using test configs, run both models for comparison
    if args.use_test_configs:
        return run_model_comparison(X_train, X_val, y_train, y_val, args)

    with mlflow.start_run():
        # Log model type for comparison
        model_type = "standard_gbm" if args.standard_gbm else "adaptive_gb"
        
        mlflow.log_params({
            "model_type": model_type,
            "n_estimators": args.n_estimators,
            "learning_rate": args.learning_rate,
            "max_depth": args.max_depth,
            "subsample": args.subsample,
            "early_stopping": args.early_stopping,
            "backend": args.backend,
            "use_gpu": args.use_gpu
        })

        if args.standard_gbm:
            # Use standard GBM with fixed learning rate (no adaptive scheduling)
            print(f"Training Standard GBM (fixed learning rate: {args.learning_rate})")
            
            if args.backend == "lightgbm":
                try:
                    import lightgbm as lgb
                    print(f"Using LightGBM backend")
                    model = lgb.LGBMRegressor(
                        n_estimators=args.n_estimators,
                        learning_rate=args.learning_rate,
                        max_depth=args.max_depth,
                        subsample=args.subsample,
                        random_state=42,
                        verbosity=-1
                    )
                    if args.use_gpu:
                        model.set_params(device='gpu')
                        print("GPU acceleration enabled")
                except ImportError:
                    print("Warning: LightGBM not available, falling back to sklearn")
                    model = GradientBoostingRegressor(
                        n_estimators=args.n_estimators,
                        learning_rate=args.learning_rate,
                        max_depth=args.max_depth,
                        subsample=args.subsample,
                        random_state=42
                    )
            else:
                print(f"Using sklearn backend")
                model = GradientBoostingRegressor(
                    n_estimators=args.n_estimators,
                    learning_rate=args.learning_rate,
                    max_depth=args.max_depth,
                    subsample=args.subsample,
                    random_state=42
                )
        else:
            # Use AdaptiveGB with adaptive learning rate scheduling
            print(f"Training AdaptiveGB (adaptive learning rate starting at: {args.learning_rate})")
            model = AdaptiveGBModel(
                n_estimators=args.n_estimators,
                learning_rate=args.learning_rate,
                max_depth=args.max_depth,
                subsample=args.subsample,
                early_stopping=args.early_stopping,
                backend=args.backend,
                use_gpu=args.use_gpu
            )
        
        # Record training time
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time

        # Multi-dimensional evaluation
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        metrics = {
            "train_mse": mean_squared_error(y_train, train_pred),
            "val_mse": mean_squared_error(y_val, val_pred),
            "train_r2": r2_score(y_train, train_pred),
            "val_r2": r2_score(y_val, val_pred),
            "training_time": training_time,
            "n_iterations": getattr(model, 'n_iter_', len(getattr(model, 'models_', [])))
        }

        # Log all metrics to MLflow
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        # 保存模型到 MLflow
        model_name = "standard_gbm_model" if args.standard_gbm else "adaptive_gb_model"
        mlflow.sklearn.log_model(model, model_name)

        print(f"Training done!")
        print(f"Model type: {model_type}")
        print(f"Training time: {training_time:.2f} seconds")
        print(f"Train MSE: {metrics['train_mse']:.4f}, Val MSE: {metrics['val_mse']:.4f}")
        print(f"Train R²: {metrics['train_r2']:.4f}, Val R²: {metrics['val_r2']:.4f}")
        print(f"Actual iterations: {metrics['n_iterations']}")
        
        if args.standard_gbm:
            print(f"Standard GBM with fixed learning rate: {args.learning_rate}")
        else:
            print(f"AdaptiveGB with adaptive learning rate starting at: {args.learning_rate}")
        
        return model, metrics

def run_model_comparison(X_train, X_val, y_train, y_val, args):
    """Run both adaptive and standard models with test configs and create comparison plots"""
    results = []
    
    print("🚀 Running Model Comparison with Test Configurations")
    print("=" * 60)
    
    for i, config in enumerate(test_configs):
        print(f"\n📊 Configuration {i+1}: {config}")
        print("-" * 40)
        
        # Test AdaptiveGB
        print("Training AdaptiveGB...")
        adaptive_model = AdaptiveGBModel(
            n_estimators=config["n_estimators"],
            learning_rate=config["learning_rate"],
            max_depth=config["max_depth"],
            subsample=config["subsample"],
            early_stopping=config.get("early_stopping", 10),  # FIXED: use config early_stopping
            backend="lightgbm",  # FIXED: force LightGBM backend for fair comparison
            use_gpu=args.use_gpu,
            verbose=True  # Enable verbose logging
        )
        
        start_time = time.time()
        adaptive_model.fit(X_train, y_train)
        adaptive_training_time = time.time() - start_time
        
        adaptive_train_pred = adaptive_model.predict(X_train)
        adaptive_val_pred = adaptive_model.predict(X_val)
        
        adaptive_metrics = {
            "train_mse": mean_squared_error(y_train, adaptive_train_pred),
            "val_mse": mean_squared_error(y_val, adaptive_val_pred),
            "train_r2": r2_score(y_train, adaptive_train_pred),
            "val_r2": r2_score(y_val, adaptive_val_pred),
            "training_time": adaptive_training_time,
            "n_iterations": getattr(adaptive_model, 'n_iter_', len(getattr(adaptive_model, 'models_', [])))
        }
        
        print(f"AdaptiveGB - Train MSE: {adaptive_metrics['train_mse']:.4f}, Val MSE: {adaptive_metrics['val_mse']:.4f}")
        print(f"AdaptiveGB - Train R²: {adaptive_metrics['train_r2']:.4f}, Val R²: {adaptive_metrics['val_r2']:.4f}")
        print(f"AdaptiveGB - Training time: {adaptive_training_time:.2f}s, Iterations: {adaptive_metrics['n_iterations']}")
        
        # Debug: Show learning rate schedule
        print(f"AdaptiveGB Learning Rate Schedule:")
        for i in range(min(10, config["n_estimators"])):
            lr = config["learning_rate"] * (0.95 ** (i // 10))
            print(f"  Iteration {i+1}: learning_rate = {lr:.6f}")
        if config["n_estimators"] > 10:
            print(f"  ... (continues with 0.95 decay every 10 iterations)")
        
        # Debug: Show training summary
        print(f"AdaptiveGB Training Summary:")
        summary = adaptive_model.get_training_summary()
        if isinstance(summary, dict):
            print(f"  Alpha stats: min={summary['alpha_stats']['min']:.6f}, max={summary['alpha_stats']['max']:.6f}, mean={summary['alpha_stats']['mean']:.6f}")
            print(f"  Learning rate stats: min={summary['learning_rate_stats']['min']:.6f}, max={summary['learning_rate_stats']['max']:.6f}")
            print(f"  Loss progression: {summary['loss_progression'][:5]} ... {summary['loss_progression'][-5:]}")
        else:
            print(f"  {summary}")
        
        # Test Standard GBM
        print("Training Standard GBM...")
        try:
            import lightgbm as lgb
            print(f"Using LightGBM backend for Standard GBM")
            standard_model = lgb.LGBMRegressor(
                n_estimators=config["n_estimators"],
                learning_rate=config["learning_rate"],
                max_depth=config["max_depth"],
                subsample=config["subsample"],
                random_state=42,
                verbosity=-1
            )
            if args.use_gpu:
                standard_model.set_params(device='gpu')
                print("GPU acceleration enabled")
        except ImportError:
            print("Warning: LightGBM not available, falling back to sklearn")
            standard_model = GradientBoostingRegressor(
                n_estimators=config["n_estimators"],
                learning_rate=config["learning_rate"],
                max_depth=config["max_depth"],
                subsample=config["subsample"],
                random_state=42
            )
        
        start_time = time.time()
        standard_model.fit(X_train, y_train)
        standard_training_time = time.time() - start_time
        
        standard_train_pred = standard_model.predict(X_train)
        standard_val_pred = standard_model.predict(X_val)
        
        standard_metrics = {
            "train_mse": mean_squared_error(y_train, standard_train_pred),
            "val_mse": mean_squared_error(y_val, standard_val_pred),
            "train_r2": r2_score(y_train, standard_train_pred),
            "val_r2": r2_score(y_val, standard_val_pred),
            "training_time": standard_training_time,
            "n_iterations": config["n_estimators"]  # Standard GBM uses all estimators
        }
        
        print(f"Standard GBM - Train MSE: {standard_metrics['train_mse']:.4f}, Val MSE: {standard_metrics['val_mse']:.4f}")
        print(f"Standard GBM - Train R²: {standard_metrics['train_r2']:.4f}, Val R²: {standard_metrics['val_r2']:.4f}")
        print(f"Standard GBM - Training time: {standard_training_time:.2f}s, Iterations: {standard_metrics['n_iterations']}")
        
        # Store results for plotting
        results.append({
            "config": config,
            "config_name": f"Config_{i+1}",
            "adaptive": {
                "model": adaptive_model,
                "metrics": adaptive_metrics
            },
            "standard": {
                "model": standard_model,
                "metrics": standard_metrics
            }
        })
    
    # Create comparison plots
    if len(results) >= 1:
        create_model_comparison_plots(results)
    
    return results

def run_multiple_configs():
    """Run multiple configurations and create comparison plots"""
    results = []
    
    print("🚀 Running Multiple Configurations Comparison")
    print("=" * 60)
    
    for i, config in enumerate(test_configs):
        print(f"\n📊 Configuration {i+1}: {config}")
        print("-" * 40)
        
        # Create temporary args object
        class TempArgs:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)
        
        args = TempArgs(
            standard_gbm=False,  # Test AdaptiveGB
            backend="sklearn",
            use_gpu=False,
            early_stopping=50,
            **config
        )
        
        try:
            model, metrics = main(args)
            results.append({
                "config": config,
                "model": model,
                "metrics": metrics,
                "config_name": f"Config_{i+1}"
            })
        except Exception as e:
            print(f"❌ Configuration {i+1} failed: {e}")
            continue
    
    if len(results) >= 2:
        create_comparison_plots(results)
    
    return results

def create_comparison_plots(results):
    """Create and save comparison plots"""
    print("\n📈 Creating Comparison Plots...")
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('AdaptiveGB Model Comparison Across Configurations', fontsize=16, fontweight='bold')
    
    # Extract data for plotting
    config_names = [r["config_name"] for r in results]
    train_mse = [r["metrics"]["train_mse"] for r in results]
    val_mse = [r["metrics"]["val_mse"] for r in results]
    train_r2 = [r["metrics"]["train_r2"] for r in results]
    val_r2 = [r["metrics"]["val_r2"] for r in results]
    training_times = [r["metrics"]["training_time"] for r in results]
    n_iterations = [r["metrics"]["n_iterations"] for r in results]
    
    # Plot 1: MSE Comparison
    x = range(len(config_names))
    width = 0.35
    axes[0, 0].bar([i - width/2 for i in x], train_mse, width, label='Train MSE', alpha=0.8)
    axes[0, 0].bar([i + width/2 for i in x], val_mse, width, label='Validation MSE', alpha=0.8)
    axes[0, 0].set_xlabel('Configuration')
    axes[0, 0].set_ylabel('Mean Squared Error')
    axes[0, 0].set_title('MSE Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(config_names)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: R² Comparison
    axes[0, 1].bar([i - width/2 for i in x], train_r2, width, label='Train R²', alpha=0.8)
    axes[0, 1].bar([i + width/2 for i in x], val_r2, width, label='Validation R²', alpha=0.8)
    axes[0, 1].set_xlabel('Configuration')
    axes[0, 1].set_ylabel('R² Score')
    axes[0, 1].set_title('R² Score Comparison')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(config_names)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Training Time
    axes[1, 0].bar(config_names, training_times, alpha=0.8, color='orange')
    axes[1, 0].set_xlabel('Configuration')
    axes[1, 0].set_ylabel('Training Time (seconds)')
    axes[1, 0].set_title('Training Time Comparison')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Iterations vs Performance
    ax4 = axes[1, 1]
    scatter = ax4.scatter(n_iterations, val_mse, s=100, alpha=0.7, c=training_times, cmap='viridis')
    ax4.set_xlabel('Number of Iterations')
    ax4.set_ylabel('Validation MSE')
    ax4.set_title('Iterations vs Performance (colored by training time)')
    ax4.grid(True, alpha=0.3)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Training Time (seconds)')
    
    # Add configuration details as text
    for i, r in enumerate(results):
        config = r["config"]
        ax4.annotate(f"LR: {config['learning_rate']}\nDepth: {config['max_depth']}", 
                     (n_iterations[i], val_mse[i]), 
                     xytext=(5, 5), textcoords='offset points', 
                     fontsize=8, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = "model_comparison_plots.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"✅ Comparison plots saved as: {plot_filename}")
    
    # Also save to MLflow
    try:
        import mlflow
        mlflow.log_artifact(plot_filename)
        print("✅ Plot logged to MLflow")
    except:
        print("⚠️ Could not log plot to MLflow")
    
    # FIXED: Don't block terminal with interactive plot
    # plt.show()  # Commented out to prevent terminal blocking
    print("📊 Plot saved successfully. Open 'model_comparison_plots.png' to view results.")
    plt.close()  # Close the plot to free memory

def create_model_comparison_plots(results):
    """Create comparison plots between adaptive and standard models"""
    print("\n📈 Creating Model Comparison Plots...")
    
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('AdaptiveGB vs Standard GBM Comparison', fontsize=16, fontweight='bold')
    
    # Extract data for plotting
    config_names = [r["config_name"] for r in results]
    
    # AdaptiveGB metrics
    adaptive_train_mse = [r["adaptive"]["metrics"]["train_mse"] for r in results]
    adaptive_val_mse = [r["adaptive"]["metrics"]["val_mse"] for r in results]
    adaptive_train_r2 = [r["adaptive"]["metrics"]["train_r2"] for r in results]
    adaptive_val_r2 = [r["adaptive"]["metrics"]["val_r2"] for r in results]
    adaptive_training_times = [r["adaptive"]["metrics"]["training_time"] for r in results]
    
    # Standard GBM metrics
    standard_train_mse = [r["standard"]["metrics"]["train_mse"] for r in results]
    standard_val_mse = [r["standard"]["metrics"]["val_mse"] for r in results]
    standard_train_r2 = [r["standard"]["metrics"]["train_r2"] for r in results]
    standard_val_r2 = [r["standard"]["metrics"]["val_r2"] for r in results]
    standard_training_times = [r["standard"]["metrics"]["training_time"] for r in results]
    
    x = range(len(config_names))
    width = 0.35
    
    # Plot 1: MSE Comparison
    axes[0, 0].bar([i - width for i in x], adaptive_train_mse, width, label='AdaptiveGB Train', alpha=0.8, color='skyblue')
    axes[0, 0].bar([i - width for i in x], adaptive_val_mse, width, label='AdaptiveGB Val', alpha=0.6, color='skyblue', hatch='//')
    axes[0, 0].bar([i for i in x], standard_train_mse, width, label='Standard GBM Train', alpha=0.8, color='lightcoral')
    axes[0, 0].bar([i for i in x], standard_val_mse, width, label='Standard GBM Val', alpha=0.6, color='lightcoral', hatch='//')
    axes[0, 0].set_xlabel('Configuration')
    axes[0, 0].set_ylabel('Mean Squared Error')
    axes[0, 0].set_title('MSE Comparison: AdaptiveGB vs Standard GBM')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(config_names)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: R² Comparison
    axes[0, 1].bar([i - width for i in x], adaptive_train_r2, width, label='AdaptiveGB Train', alpha=0.8, color='skyblue')
    axes[0, 1].bar([i - width for i in x], adaptive_val_r2, width, label='AdaptiveGB Val', alpha=0.6, color='skyblue', hatch='//')
    axes[0, 1].bar([i for i in x], standard_train_r2, width, label='Standard GBM Train', alpha=0.8, color='lightcoral')
    axes[0, 1].bar([i for i in x], standard_val_r2, width, label='Standard GBM Val', alpha=0.6, color='lightcoral', hatch='//')
    axes[0, 1].set_xlabel('Configuration')
    axes[0, 1].set_ylabel('R² Score')
    axes[0, 1].set_title('R² Score Comparison: AdaptiveGB vs Standard GBM')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(config_names)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Training Time Comparison
    axes[1, 0].bar([i - width/2 for i in x], adaptive_training_times, width, label='AdaptiveGB', alpha=0.8, color='skyblue')
    axes[1, 0].bar([i + width/2 for i in x], standard_training_times, width, label='Standard GBM', alpha=0.8, color='lightcoral')
    axes[1, 0].set_xlabel('Configuration')
    axes[1, 0].set_ylabel('Training Time (seconds)')
    axes[1, 0].set_title('Training Time Comparison')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(config_names)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Performance vs Time Scatter
    ax4 = axes[1, 1]
    # AdaptiveGB points
    scatter1 = ax4.scatter(adaptive_training_times, adaptive_val_mse, s=100, alpha=0.7, 
                           c='skyblue', marker='o', label='AdaptiveGB')
    # Standard GBM points
    scatter2 = ax4.scatter(standard_training_times, standard_val_mse, s=100, alpha=0.7, 
                           c='lightcoral', marker='s', label='Standard GBM')
    
    ax4.set_xlabel('Training Time (seconds)')
    ax4.set_ylabel('Validation MSE')
    ax4.set_title('Training Time vs Performance')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Add configuration details as annotations
    for i, r in enumerate(results):
        config = r["config"]
        # Annotate AdaptiveGB point
        ax4.annotate(f"Config{i+1}\nLR: {config['learning_rate']}\nDepth: {config['max_depth']}", 
                     (adaptive_training_times[i], adaptive_val_mse[i]), 
                     xytext=(5, 5), textcoords='offset points', 
                     fontsize=8, bbox=dict(boxstyle='round,pad=0.3', facecolor='skyblue', alpha=0.7))
        # Annotate Standard GBM point
        ax4.annotate(f"Config{i+1}\nLR: {config['learning_rate']}\nDepth: {config['max_depth']}", 
                     (standard_training_times[i], standard_val_mse[i]), 
                     xytext=(5, -15), textcoords='offset points', 
                     fontsize=8, bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.7))
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = "adaptive_vs_standard_comparison.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"✅ Model comparison plots saved as: {plot_filename}")
    
    # Also save to MLflow
    try:
        import mlflow
        mlflow.log_artifact(plot_filename)
        print("✅ Comparison plot logged to MLflow")
    except:
        print("⚠️ Could not log plot to MLflow")
    
    # FIXED: Don't block terminal with interactive plot
    # plt.show()  # Commented out to prevent terminal blocking
    print("📊 Plot saved successfully. Open 'adaptive_vs_standard_comparison.png' to view results.")
    plt.close()  # Close the plot to free memory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AdaptiveGB or Standard GBM models")
    parser.add_argument("--standard-gbm", action="store_true", 
                       help="Use standard GBM instead of AdaptiveGB (fixed learning rate)")
    parser.add_argument("--backend", default="lightgbm", choices=["sklearn", "lightgbm"],
                       help="Backend for both model types (sklearn or lightgbm, FIXED: default to lightgbm)")
    parser.add_argument("--use-gpu", action="store_true",
                       help="Use GPU acceleration (LightGBM backend only)")
    parser.add_argument("--n-estimators", type=int, default=500,
                       help="Number of estimators (default: 500 from test configs)")
    parser.add_argument("--learning-rate", type=float, default=0.1,
                       help="Learning rate (FIXED: increased from 0.05)")
    parser.add_argument("--max-depth", type=int, default=6,
                       help="Maximum depth of trees (default: 6 from test configs)")
    parser.add_argument("--subsample", type=float, default=0.8,
                       help="Subsample ratio (default: 0.8 from test configs)")
    parser.add_argument("--early-stopping", type=int, default=10,
                       help="Early stopping rounds (AdaptiveGB only, FIXED: reduced from 50)")
    parser.add_argument("--use-test-configs", action="store_true",
                       help="Run both adaptive and standard models with test configs for comparison")
    
    args = parser.parse_args()
    
    if args.use_test_configs:
        main(args)
    else:
        main(args)

