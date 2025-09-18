from .simple_loss import SimpleLoss
from .worst_negative_mining_loss import WorstNegativeMiningLoss
from .random_negative_mining_loss import RandomNegativeMiningLoss
from .focal_loss import FocalLoss
from .detection import Detection
from .metrics import precision_function, recall_function, f1_function
from .compute_metrics_dataset import compute_metrics_dataset

loss_functions = {
    "simple": SimpleLoss,
    "worst_negative_mining": WorstNegativeMiningLoss,
    "focal": FocalLoss,
    "random_negative_mining": RandomNegativeMiningLoss,

}

available_score_functions = {
    "precision": precision_function(),
    "recall": recall_function(),
    "f1": f1_function(),
}

__all__ = [
    "loss_functions"
    "Detection",
    "available_score_functions",
    "compute_metrics_dataset",
]
