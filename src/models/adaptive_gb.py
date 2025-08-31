import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.ensemble import GradientBoostingRegressor
import math
import warnings

# optional imports
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

try:
    from distributed import Client, wait
    DASK_AVAILABLE = True
except Exception:
    DASK_AVAILABLE = False


class AdaptiveGBModel(BaseEstimator, RegressorMixin):
    """
    Adaptive Gradient Boosting with optional LightGBM (GPU) weak learners and optional Dask client
    for parallel prediction/residual computation.

    Parameters
    ----------
    n_estimators : int
    learning_rate : float
    max_depth : int
    subsample : float
    early_stopping : int
    backend : {'sklearn', 'lightgbm'}  -- if 'lightgbm' and LightGBM installed, will use LGBMRegressor.
    use_gpu : bool -- only meaningful when backend == 'lightgbm' and LightGBM supports GPU.
    dask_client : distributed.Client or None -- if provided, predictions/residuals are computed via Dask.
    n_partitions : int -- when using dask_client, number of data partitions to split into for parallel predict.
    verbose : bool
    """

    def __init__(self, n_estimators=100, learning_rate=0.1,
                 max_depth=3, subsample=0.8, early_stopping=10,
                 backend='sklearn', use_gpu=False, dask_client=None,
                 n_partitions=8, verbose=False):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.early_stopping = int(early_stopping)
        self.backend = backend
        self.use_gpu = bool(use_gpu)
        self.dask_client = dask_client
        self.n_partitions = int(n_partitions)
        self.verbose = bool(verbose)

        if self.backend == 'lightgbm' and not LGB_AVAILABLE:
            warnings.warn("lightgbm not installed; falling back to sklearn backend")
            self.backend = 'sklearn'
        if self.dask_client is not None and not DASK_AVAILABLE:
            warnings.warn("dask.distributed not installed; ignoring dask_client")
            self.dask_client = None

    # ---------- helpers for distributed prediction ----------
    def _partition_indices(self, n_samples):
        # return list of (start, end) indices for partitions
        if self.n_partitions <= 1:
            return [(0, n_samples)]
        sizes = [n_samples // self.n_partitions] * self.n_partitions
        for i in range(n_samples % self.n_partitions):
            sizes[i] += 1
        bounds = []
        start = 0
        for s in sizes:
            end = start + s
            bounds.append((start, end))
            start = end
        # remove empty partitions
        return [b for b in bounds if b[1] > b[0]]

    def _parallel_predict(self, model, X):
        """
        Compute model.predict(X) possibly using dask_client to parallelize across rows.
        Returns 1d numpy array of predictions.
        """
        if self.dask_client is None:
            return model.predict(X)

        n = X.shape[0]
        parts = self._partition_indices(n)
        futures = []
        client = self.dask_client
        for (s, e) in parts:
            Xpart = X[s:e]
            # submit a small callable that calls model.predict on the worker
            # model must be picklable; for sklearn / lightgbm wrappers it typically is.
            fut = client.submit(lambda m, xp: m.predict(xp), model, Xpart)
            futures.append(fut)
        wait(futures)
        parts_preds = client.gather(futures)
        return np.concatenate(parts_preds, axis=0)

    # ---------- fit / predict ----------
    def fit(self, X, y):
        X, y = check_X_y(X, y)
        n_samples = X.shape[0]

        self.X_ = X
        self.y_ = y
        self.models_ = []
        self.alphas_ = []
        self.training_history_ = []  # Store training history for debugging
        current_pred = np.zeros_like(y, dtype=float)
        best_loss = float('inf')
        no_improve = 0

        for i in range(self.n_estimators):
            residual = y - current_pred

            # subsample indices
            m = max(1, int(self.subsample * n_samples))
            idx = np.random.choice(n_samples, m, replace=False)
            X_sub, r_sub = X[idx], residual[idx]

            # pick base learner depending on backend
            if self.backend == 'lightgbm':
                # LGBM with n_estimators=1 to mimic a weak learner for additive model
                params = {
                    'max_depth': self.max_depth,
                    'n_estimators': 1,
                    'verbosity': -1,
                }
                if self.use_gpu:
                    params['device'] = 'gpu'
                    # additional gpu-friendly params can be added if needed
                model = lgb.LGBMRegressor(**params)
            else:
                # sklearn GradientBoostingRegressor with 1 estimator (a single-tree booster)
                model = GradientBoostingRegressor(max_depth=self.max_depth, n_estimators=1)

            # train on subsample residual
            model.fit(X_sub, r_sub)

            # compute predictions of this weak learner on full X in parallel if client provided
            pred = self._parallel_predict(model, X)

            # compute alpha - FIXED: add minimum alpha threshold
            numerator = float(np.dot(residual, pred))
            denominator = float(np.dot(pred, pred))
            alpha = numerator / denominator if denominator > 1e-10 else 0.0
            
            # Apply minimum alpha threshold to prevent too small updates
            min_alpha = 0.001  # Minimum alpha value
            if abs(alpha) < min_alpha:
                alpha = min_alpha if alpha >= 0 else -min_alpha

            # apply learning rate schedule (adaptive) - FIXED: less aggressive decay
            # Use slower decay: 0.98 every 20 iterations instead of 0.95 every 10
            decay_factor = 0.98 ** (i // 20)
            base_lr = max(self.learning_rate * decay_factor, 0.01)  # Minimum LR of 0.01
            
            # Dynamic learning rate adjustment based on loss improvement
            if i > 0 and hasattr(self, 'training_history_') and len(self.training_history_) > 0:
                prev_loss = self.training_history_[-1]['loss']
                loss_improvement = (prev_loss - current_loss) / prev_loss if prev_loss > 0 else 0
                
                # If loss improvement is small, increase learning rate slightly
                if loss_improvement < 0.001:  # Less than 0.1% improvement
                    adaptive_lr = min(base_lr * 1.1, self.learning_rate)  # Increase by 10%, but cap at original LR
                else:
                    adaptive_lr = base_lr
                
                # FIXED: If we've had many iterations with small improvements, reset learning rate
                if i > 50 and no_improve > 20:
                    adaptive_lr = min(adaptive_lr * 1.5, self.learning_rate)  # Boost learning rate
                    if self.verbose:
                        print(f"[Iter {i+1}] Boosting learning rate to {adaptive_lr:.6f} due to stalled training")
            else:
                adaptive_lr = base_lr
            
            alpha *= adaptive_lr

            # update ensemble prediction
            current_pred += alpha * pred

            # compute loss and early stopping - FIXED: better stopping criteria
            current_loss = float(np.mean((y - current_pred) ** 2))
            
            # Store training history
            history_entry = {
                'iteration': i + 1,
                'loss': current_loss,
                'alpha': alpha,
                'learning_rate': adaptive_lr,
                'best_loss': best_loss,
                'residual_norm': float(np.linalg.norm(residual)),
                'pred_norm': float(np.linalg.norm(pred))
            }
            self.training_history_.append(history_entry)
            
            if self.verbose:
                print(f"[Iter {i+1}] loss={current_loss:.6f} alpha={alpha:.6f} lr={adaptive_lr:.6f} best_loss={best_loss:.6f}")

            # Improved early stopping: consider both loss improvement and alpha magnitude
            loss_improved = current_loss < best_loss - 1e-12
            alpha_significant = abs(alpha) > 0.001  # Alpha should be meaningful
            
            if loss_improved and alpha_significant:
                best_loss = current_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.early_stopping:
                    if self.verbose:
                        print(f"Early stopping at iter {i+1} (no_improve={no_improve}, alpha={alpha:.6f})")
                    # still save this model (optional)
                    self.models_.append(model)
                    self.alphas_.append(alpha)
                    break

            # store weak learner and alpha
            self.models_.append(model)
            self.alphas_.append(alpha)

        # final metadata
        self.n_iter_ = len(self.models_)
        return self
    
    def get_training_summary(self):
        """Get a summary of the training process for debugging"""
        if not hasattr(self, 'training_history_') or not self.training_history_:
            return "No training history available"
        
        history = self.training_history_
        summary = {
            'total_iterations': len(history),
            'final_loss': history[-1]['loss'],
            'best_loss': history[-1]['best_loss'],
            'alpha_stats': {
                'min': min(h['alpha'] for h in history),
                'max': max(h['alpha'] for h in history),
                'mean': np.mean([h['alpha'] for h in history]),
                'std': np.std([h['alpha'] for h in history])
            },
            'learning_rate_stats': {
                'min': min(h['learning_rate'] for h in history),
                'max': max(h['learning_rate'] for h in history),
                'mean': np.mean([h['learning_rate'] for h in history])
            },
            'loss_progression': [h['loss'] for h in history[:10]] + ['...'] + [h['loss'] for h in history[-10:]] if len(history) > 20 else [h['loss'] for h in history]
        }
        return summary

    def predict(self, X):
        X = check_array(X)
        n = X.shape[0]
        pred = np.zeros(n, dtype=float)
        for model, alpha in zip(self.models_, self.alphas_):
            part_pred = self._parallel_predict(model, X)
            pred += alpha * part_pred
        return pred

    # convenience to save and load (simple)
    def save(self, path):
        import joblib
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        import joblib
        return joblib.load(path)
