"""Part 3 - Deep-learning detectors (requires PyTorch)."""
from .data import DetectionDataset, csi_inputs, generate_dataset, make_inputs, no_csi_inputs
from .models import AxisNet, DeepSICNet, MLPDetector, SymbolClassifier, build_model
from .train import (
    DeepSICDetector,
    NeuralBitDetector,
    TrainConfig,
    detector_from_checkpoint,
    load_checkpoint,
    predict_logits,
    save_checkpoint,
    train_bitwise,
    train_deepsic,
)

__all__ = [
    "DetectionDataset", "generate_dataset", "csi_inputs", "no_csi_inputs", "make_inputs",
    "MLPDetector", "AxisNet", "SymbolClassifier", "DeepSICNet", "build_model",
    "TrainConfig", "train_bitwise", "train_deepsic", "predict_logits", "save_checkpoint",
    "load_checkpoint", "NeuralBitDetector", "DeepSICDetector", "detector_from_checkpoint",
]
