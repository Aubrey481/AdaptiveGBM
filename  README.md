# AdaptiveGBModel HPC/GPU Version

This project implements an **Adaptive Gradient Boosting** model with:
- **Distributed prediction** via Dask (local or Slurm cluster)
- **GPU acceleration** via LightGBM
- **HPC compatibility** with Slurm job submission

## Run locally
```bash
python train.py --backend sklearn
python train.py --backend lightgbm
```

## check MLflow
```bash
source venv/bin/activate && mlflow ui --port 5001
```
