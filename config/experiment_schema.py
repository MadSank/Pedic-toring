from typing import List, Literal
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    source: Literal["real", "synthetic"] = "real"
    months: List[str] = Field(default_factory=lambda: ["2026-07", "2026-08"])
    raw_dir: str = "data/raw"
    extracted_dir: str = "data/extracted"
    processed_dir: str = "data/processed"
    synthetic_dir: str = "data/synthetic"


class ExperimentConfig(BaseModel):
    horizons: List[int] = Field(default_factory=lambda: [6, 24])
    alpha_values: List[int] = Field(default_factory=lambda: [0, 1, 2, 4, 8, 16, 32])
    random_seed: int = 42
    train_fraction: float = 0.6


class LogisticRegressionConfig(BaseModel):
    C: float = 1.0
    max_iter: int = 1000


class HistGradientBoostingConfig(BaseModel):
    max_iter: int = 200
    max_depth: int = 6
    learning_rate: float = 0.1


class ModelsConfig(BaseModel):
    logistic_regression: LogisticRegressionConfig = Field(default_factory=LogisticRegressionConfig)
    hist_gradient_boosting: HistGradientBoostingConfig = Field(default_factory=HistGradientBoostingConfig)


class OutputConfig(BaseModel):
    results_dir: str = "results"
    figure_format: str = "png"


class AppConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
