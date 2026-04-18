from sklearn.ensemble import RandomForestClassifier


def create_model():
    """
    Random Forest classifier
    """

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )

    return model