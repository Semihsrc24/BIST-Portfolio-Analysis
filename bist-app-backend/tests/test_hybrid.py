import numpy as np
import pandas as pd
import pytest

from package.headlines import symbols_in
from package.hybrid import NewsModel, blend, news_features, score_articles, vectorizer
from package.services import analysis_service as service
from package.ensemble import adjust


def test_legacy_headlines_use_download_location_when_original_is_missing(tmp_path, monkeypatch):
    from scripts.train_sentiment import read_archive
    monkeypatch.chdir(tmp_path)
    for folder, title in [("v2", "Yeni arşiv"), ("processed", "Eski arşiv")]:
        target = tmp_path / "data" / folder
        target.mkdir(parents=True)
        pd.DataFrame([dict(tarih="2020-01-01", saat="12:30", konu=title, label="Pozitif")]).to_csv(
            target / "headlines.csv.gz", index=False)
        assert read_archive().title.tolist() == [title]


@pytest.fixture
def model():
    tfidf = vectorizer().fit(["aselsan rekor kar", "aselsan zarar"])
    coef = np.zeros((3, len(tfidf.vocabulary_)))
    coef[2, tfidf.vocabulary_["kar"]] = 5
    coef[0, tfidf.vocabulary_["zarar"]] = 5
    return NewsModel(tfidf, coef, np.zeros(3),
                     np.array([[-.4, 0, .4], [0, 0, 0], [0, 0, 0], [0, 0, 0]]))


def item(when, title="Aselsan rekor kâr"):
    return dict(symbol="ASELS", published_at=when, title=title)


def test_time_cutoff_and_duplicate_titles(model):
    articles = [item("2026-04-06T20:59:59Z", "Aselsan zarar"),
                item("2026-04-06T21:00:00Z", "Aselsan rekor kar"),
                item("2026-04-09T20:59:59Z", "ASELSAN REKOR KAR!"),
                item("2026-04-09T21:00:00Z", "Aselsan zarar")]
    x = news_features(["2026-04-10"], score_articles(articles, model))
    assert x[0, 3] == 1 and x[0, 0] > 0
    assert news_features(["2026-04-15"], score_articles(articles, model))[0, 3] == 0


def test_blend_roundtrip_and_direction(tmp_path, model):
    path = tmp_path / "model.json.gz"
    model.save(path)
    restored = NewsModel.load(path)
    titles = ["Aselsan rekor kar", "Aselsan zarar"]
    np.testing.assert_allclose(restored.predict(titles), model.predict(titles))
    p = np.full((3, 3), 1/3)
    news = np.array([[.7, .2, 1., 2.], [-.7, .2, 1., 2.], [0., 0., 0., 0.]])
    result = blend(p, news, restored.weights)
    np.testing.assert_allclose(result.sum(axis=1), 1)
    assert result[0, 2] > p[0, 2] > result[1, 2]
    np.testing.assert_array_equal(result[2], p[2])


def test_hybrid_and_provider_outage(monkeypatch, model):
    monkeypatch.setattr(service, "load_news", lambda: model)
    p = np.array([[.3, .4, .3]])
    day = pd.Timestamp("2026-04-10")
    monkeypatch.setattr(service, "latest", lambda code: None)
    unchanged, info = service.combine_news("ASELS.IS", "yahoo", day, p)
    np.testing.assert_array_equal(unchanged, p[0])
    assert info["news_status"] == "unavailable"
    monkeypatch.setattr(service, "latest", lambda code: [item("2026-04-09T10:00:00Z", "Aselsan rekor kar")])
    changed, info = service.combine_news("ASELS.IS", "yahoo", day, p)
    assert info["model_mode"] == "hybrid" and info["news_count"] == 1
    assert changed[2] > p[0, 2]
    assert service.combine_news("ASELS.IS", "archive", day, p)[1]["news_status"] == "archive"


def test_ticker_boundaries():
    assert symbols_in("AKBANK, Aselsan") == ["ASELS", "AKBNK"]
    assert symbols_in("THYAO'nun bilançosu") == ["THYAO"]
    assert symbols_in("Yüzlerce şişe ve xTHYAO") == []


def test_adaptive_prior():
    x = pd.DataFrame({"sell_share_180": [.5], "quiet_share_180": [.3], "buy_share_180": [.2]})
    p = np.array([[.25, .40, .35]])
    corrected = adjust(p, x, [.25, .40, .35], 180, .75)
    assert corrected[0, 0] > p[0, 0] and corrected[0, 2] < p[0, 2]
    np.testing.assert_allclose(corrected.sum(axis=1), 1.)
