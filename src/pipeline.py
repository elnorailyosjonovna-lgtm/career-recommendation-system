from sklearn.pipeline import Pipeline
from src.preprocessing import create_vectorizer
from src.model import create_model


def create_pipeline():

    pipeline = Pipeline([
        ("tfidf", create_vectorizer()),
        ("classifier", create_model())
    ])

    return pipeline