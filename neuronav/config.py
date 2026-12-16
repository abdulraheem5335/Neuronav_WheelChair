"""All tunable numbers in one place, so the evaluator can see every assumption."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"


@dataclass
class EEGConfig:
    fs: int = 128                 # every dataset is resampled to this rate (Hz)
    band: tuple = (4.0, 38.0)     # causal band-pass, like an online system would use
    win_s: float = 2.0            # decoder window length (s)
    step_s: float = 0.25          # a new decoder output every 0.25 s
    mi_train_start: float = 0.5   # MI windows used for training start 0.5..2.0 s after the cue
    mi_train_end: float = 2.0
    stream_pre_cue: float = 1.0   # streamed MI starts 1 s before the cue (realistic onset ramp)


@dataclass
class TrainConfig:
    epochs: int = 100
    patience: int = 20
    batch: int = 64
    lr: float = 1e-3
    dropout: float = 0.25
    seed: int = 0
    conformal_alpha: float = 0.1  # conformal sets cover the true class >= 90% of the time


@dataclass
class FusionConfig:
    vision_weight: float = 1.0    # alpha: how much the vision prior counts
    evidence_scale: float = 0.25  # lambda: overlapping windows are correlated, so each counts < 1
    hazard: float = 0.10          # chance per 0.25 s step that the user starts the command
    commit_p: float = 0.90        # commit to a branch when its posterior passes this
    commit_s_within: float = 1.5  # m: "straight" (the default) is only locked in this close
    habit_weight: float = 0.0     # optional learned habit prior (0 = off)


@dataclass
class MotionConfig:
    v_cruise: float = 1.0         # m/s, typical indoor powered-wheelchair speed
    v_min_factor: float = 0.35    # speed factor when completely unsure
    a_brake: float = 0.5          # m/s^2 comfortable braking
    d_safe: float = 0.6           # m, stop this far before the junction if still unsure
    perception_range: float = 8.0  # m, vision sees a junction this far ahead
    reaction_s: float = 0.75      # s, user starts imagining this long after the junction appears
    wait_timeout_s: float = 12.0  # s, then fall back to the safe default
    dt: float = 0.25              # s, simulation step = EEG step


@dataclass
class Config:
    eeg: EEGConfig = field(default_factory=EEGConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)


CFG = Config()
