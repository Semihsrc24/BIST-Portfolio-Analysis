"""Load exactly the policy frozen on validation, retaining the existing web contract."""
import hashlib
import json
import os
from functools import lru_cache
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import softmax

from .v2 import DATA, MODEL, COLUMNS, NEWS, LENGTH, LABELS, SEQ, signals, inputs_ok


class Predictor:
    def __init__(self, folder=MODEL):
        config = json.loads((folder / "policy.json").read_text())
        if config["labels"] != LABELS or config["columns"] != COLUMNS:
            raise ValueError("Model contract changed")
        self.mix = config["mix"]
        self.bias = config["buy_weight"]
        self.lock = Lock()
        self.sentiment = None
        if os.getenv("BIST_NEWS_FUSION") == "1":
            source = folder.parent if folder.name == "live" else folder
            self.sentiment = json.loads((source / "sentiment.json").read_text())
        def artifact(path):
            f = folder / path
            if hashlib.sha256(f.read_bytes()).hexdigest() != config["sha256"][path]:
                raise ValueError("Wrong model bundle")
            return f
        artifact("news.json.gz")
        if self.mix[0]:
            self.xgb = xgb.Booster()
            self.xgb.load_model(artifact("xgb.ubj"))
            self.xgb.set_param({"nthread":1})
        if self.mix[1]:
            self.lgb = lgb.Booster(model_file=str(artifact("lgb.txt")))
        if self.mix[2]:
            import torch
            from safetensors.torch import load_file
            from .v2_net import SequenceModel
            torch.set_num_threads(2)
            self.net = SequenceModel(len(SEQ))
            self.net.load_state_dict(load_file(artifact("lstm.safetensors")))
            self.net.eval()
            self.scaler = json.loads(artifact("lstm.json").read_text())

    def predict(self, frame):
        if len(frame)<LENGTH or not inputs_ok(frame).iloc[-1]:
            raise ValueError("Incomplete feature history")
        # Counterfactual without news, then observed news, both with the same decision policy.
        rows = np.repeat(frame[COLUMNS].tail(1).to_numpy(np.float32),2,axis=0)
        rows[0,-len(NEWS):]=0
        p = np.zeros((2,3))
        with self.lock:
            if self.mix[0]:
                p += self.mix[0]*self.xgb.inplace_predict(rows).astype(float)
            if self.mix[1]:
                p += self.mix[1]*self.lgb.predict(rows,num_threads=1)
            if self.mix[2]:
                import torch
                x = frame[SEQ].tail(LENGTH).to_numpy(np.float32)
                x = ((x - np.array(self.scaler["mean"],np.float32)) / np.array(self.scaler["std"],np.float32)).clip(-6,6)
                with torch.inference_mode():
                    logits = self.net(torch.from_numpy(x[None,:]))[0,:3].numpy()
                p += self.mix[2]*softmax(logits)
        if self.sentiment and rows[1,-1] > 0:
            shift = (rows[1,-3] - self.sentiment["center"]) * np.asarray(self.sentiment["weights"])
            p[1] = softmax(np.log(p[1]) + shift.clip(-.1,.1))
        if not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-5):
            raise ValueError("Invalid output")
        return p, int((p[1]*[1,1,self.bias]).argmax())


@lru_cache(maxsize=1)
def calendar():
    path = DATA / "calendar.csv"
    return pd.DatetimeIndex(pd.read_csv(path,parse_dates=["date"]).date) if path.exists() else pd.DatetimeIndex([])


@lru_cache(maxsize=1)
def news_archive():
    paths = [DATA / f for f in ("tone.csv.gz","rss.csv.gz") if (DATA / f).is_file()]
    if not paths:
        return {}
    articles = pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
    articles.published_at = pd.to_datetime(articles.published_at,format="mixed",utc=True)
    return dict(list(articles.groupby("symbol")))


def transform(history, articles):
    bars = history.sort_values("date").set_index("date").tail(180)
    days = calendar()
    if len(days):
        local = days[(days>=bars.index[0]) & (days<=bars.index[-1])]
        bars = bars.reindex(local.union(bars.index))
    return signals(bars, articles)
