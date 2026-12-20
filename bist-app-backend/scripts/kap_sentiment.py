"""Score official material-event summaries independently of the RSS stream."""
import torch
import pandas as pd

from package.bert_news import BertNews
from .collect_kap import CACHE


def run():
    torch.set_num_threads(3)
    frame = pd.read_csv(CACHE / "announcements.csv.gz").fillna("")
    frame = frame[frame.kind == "ODA"].copy()
    text = frame.summary.str.strip().replace("", None).fillna(frame.title)
    unique = text.drop_duplicates()
    prediction = BertNews().predict(unique)
    score = dict(zip(unique, prediction[:, 2] - prediction[:, 0]))
    frame["tone"] = text.map(score)
    frame[["id", "symbol", "tone"]].to_csv(CACHE / "tone.csv", index=False)
    print(len(frame), len(unique))


if __name__ == "__main__":
    run()
