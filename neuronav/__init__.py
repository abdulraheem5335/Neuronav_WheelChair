"""NeuroNav MVP: vision-detected paths + motor-imagery EEG, fused with calibrated probabilities.

Modules
  eeg       load public EEG datasets, filter, cut windows, Euclidean alignment
  decoder   EEGNet + temperature scaling + conformal sets (calibrated probabilities)
  vision    walkable-floor / door / person segmentation -> branch probabilities
  fusion    anticipatory Bayesian evidence accumulation + confidence-paced speed
  sim       2-D route simulator, baselines and the virtual-user benchmark
  demo      renders the corridor-video demo with real EEG streamed through the decoder
"""

CLASSES = ("left", "right", "rest")  # decoder outputs, in this order
BRANCHES = ("L", "S", "R")           # left / straight / right
CLASS_FOR_BRANCH = {"L": 0, "S": 2, "R": 1}  # rest = keep going straight
