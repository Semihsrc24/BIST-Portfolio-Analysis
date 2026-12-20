"""Store native booster formats together with the exact prediction contract."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .features import BASE_FEATURES, DOWN, FEATURES, HORIZON, LABELS, UP

CONTRACT = dict(version=3, features=FEATURES, labels=LABELS, horizon=HORIZON, down=DOWN, up=UP)
BASE_CONTRACT = dict(CONTRACT, version=2, features=BASE_FEATURES)
MODEL_PATH = Path(__file__).resolve().parents[1] / "saved_models" / "signals.zip"


def serving_variant():
    variant = os.getenv("BIST_MODEL_VARIANT", "auto")
    if variant == "auto":
        return "v4" if (MODEL_PATH.parent / "v4/policy.json").exists() else "v2"
    if variant not in ("base", "v2", "v4"):
        raise ValueError("Use BIST_MODEL_VARIANT=v4 (or v2 / base)")
    return variant


def serving_directory():
    variant = serving_variant()
    if variant == "v4":
        return MODEL_PATH.parent / "v4"
    if variant != "v2":
        return MODEL_PATH.parent
    folder = MODEL_PATH.parent / "v2"
    return folder / "live" if (folder / "live/policy.json").exists() else folder


def market_multiplier(train, start, prior):
    """Shrink the last 90 calendar days of finalized labels toward the fit prior."""
    if train.target_date.max() >= start:
        raise ValueError("Prior includes unfinished targets")
    observed = train[train.target_date >= start - pd.Timedelta(days=90)]
    counts = np.bincount(observed.target, minlength=3)
    prior = np.asarray(prior)
    return np.sqrt(((counts + 1000 * prior) / (len(observed) + 1000)) / prior)


def apply_market_multiplier(p, multiplier):
    factors = np.asarray(multiplier)
    if factors.shape != (3,) or not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Invalid class multiplier")
    weighted = p * factors
    return weighted / weighted.sum(axis=1, keepdims=True)


def calibrate(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.clip(probabilities, 1e-12, 1) ** (1 / temperature)
    return scaled / scaled.sum(axis=1, keepdims=True)


def adjust(probs, frame, prior, window, power):
    if not power:
        return probs
    columns = [f"{label}_share_{window}" for label in ("sell", "quiet", "buy")]
    recent = frame[columns].to_numpy()
    if not np.isfinite(recent).all():
        raise ValueError("Incomplete rolling class frequencies")
    prior = np.asarray(prior)
    ratio = (recent * .8 + prior * .2) / prior
    adjusted = probs * ratio ** power
    return adjusted / adjusted.sum(axis=1, keepdims=True)


@dataclass
class Ensemble:
    xgb_model: xgb.Booster
    lgb_model: lgb.Booster
    temperature: float = 1.0

    class_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)

    prior: tuple = (1/3, 1/3, 1/3)
    window: int = 180
    power: float = 0.

    def decide(self, proba: np.ndarray) -> np.ndarray:
        return (proba * np.asarray(self.class_weights)).argmax(axis=-1)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.xgb_model.feature_names]
        if not np.isfinite(x).all().all():
            raise ValueError("Missing model features")
        first = self.xgb_model.inplace_predict(x)
        second = self.lgb_model.predict(x, num_threads=1, validate_features=True)
        if first.shape != second.shape or first.shape != (len(x), len(LABELS)):
            raise ValueError("Unexpected class dimensions")
        raw = adjust((first + second) / 2, frame, self.prior, self.window, self.power)
        return calibrate(raw, self.temperature)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        contract = BASE_CONTRACT if self.xgb_model.feature_names == BASE_FEATURES else CONTRACT
        temp = path.with_suffix(".tmp")
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
            metadata = dict(contract, temperature=self.temperature, weights=self.class_weights,
                            prior=self.prior, window=self.window, power=self.power)
            archive.writestr("metadata.json", json.dumps(metadata))
            archive.writestr("xgb.ubj", self.xgb_model.save_raw(raw_format="ubj"))
            archive.writestr("lgb.txt", self.lgb_model.model_to_string())
        temp.replace(path)

    @classmethod
    def load(cls, path: Path):
        with ZipFile(path) as archive:
            config = json.loads(archive.read("metadata.json"))
            temperature = float(config.pop("temperature"))
            weights = tuple(config.pop("weights"))
            prior = tuple(config.pop("prior", (1/3, 1/3, 1/3)))
            window = config.pop("window", 180)
            power = config.pop("power", 0.)
            if (len(prior) != 3 or min(prior) <= 0 or not np.isclose(sum(prior), 1)
                    or window not in (60, 120, 180) or not 0 <= power <= 1):
                raise ValueError("Invalid prior adjustment")
            if len(weights) != 3 or not all(0 < w < 10 for w in weights):
                raise ValueError("Invalid decision weights")
            if config not in (CONTRACT, BASE_CONTRACT) or not 0 < temperature < 10:
                raise ValueError("Incompatible model. Retrain with scripts.train_model")
            first = xgb.Booster()
            first.load_model(bytearray(archive.read("xgb.ubj")))
            first.set_param({"nthread": 1})
            second = lgb.Booster(model_str=archive.read("lgb.txt").decode())
            if first.feature_names != config["features"] or second.feature_name() != config["features"]:
                raise ValueError("Unexpected feature names")
            return cls(first, second, temperature, weights, prior, window, power)
