from __future__ import annotations
from dataclasses import dataclass

@dataclass
class ExperimentConfig:
    # Dataset
    dataset: str 

    # Feature extraction
    n_formulas: int
    depth_max: int 
    until_weight: float

    # Classifier
    cv: int
    cut_point: float      # glmnet: pick the sparsest lambda within cut_point SEs of the best CV score
    fit_intercept: bool

    # Seeding
    base_seed: int  # run i uses seed=base_seed+i

    # Hardware
    device: str
