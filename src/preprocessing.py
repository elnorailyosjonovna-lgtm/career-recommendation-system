from sklearn.feature_extraction.text import TfidfVectorizer


def create_vectorizer():
    """
    Convert skill text into numerical features
    """

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )

    return vectorizer