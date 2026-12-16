"""The six 4-class models first trained for the robotic arm, reused to command the wheelchair.

  nets      the network definitions, exactly as trained on Kaggle (arm_training/notebooks/05)
  decoders  load the saved weights and turn live EEG into left / right / rest / feet / tongue
  commands  turn those probabilities into chair commands (left, right, go, stop) and log every step
"""
