"""Score the history used to fit fusion and the independent price evaluation panels."""
import pandas as pd
import torch
from package.bert_news import BertNews
from package.headlines import symbols_in
from package.hybrid import score_articles
from package.sequence_data import DATA
from .control_panel import identify
from .train_sentiment import read_archive


def score():
    torch.set_num_threads(4)
    model = BertNews()
    archive = read_archive()
    archive = archive[(archive.tarih >= "2024-06-08") & (archive.tarih < "2025-07-01")].copy()
    archive["symbol"] = archive.title.map(symbols_in)
    historical = archive[archive.symbol.str.len() == 1].explode("symbol")
    for name, match in (("historical", None), ("recent", symbols_in), ("control", identify)):
        if match is None:
            frame = historical
        else:
            frame = pd.read_csv(DATA / f"{name}_headlines.csv").dropna()
            frame = frame[[match(r.title) == [r.symbol] for r in frame.itertuples()]]
        scored = score_articles(frame[["symbol", "published_at", "title"]].to_dict("records"), model)
        scored.drop(columns="title").to_csv(DATA / f"bert_{name}.csv.gz", index=False)
        print(name, len(scored), flush=True)


if __name__ == "__main__":
    score()
