"""XGBoost classifier interface for the FakeNews Flask web app."""

from FakeNewsDetection.Classifiers.model_store import predict_news


def XgTest(dt):
    """Return 0 for real news and 1 for fake news."""
    return predict_news("xgboost", dt)
