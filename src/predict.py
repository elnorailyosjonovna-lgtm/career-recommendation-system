from joblib import load
import numpy as np
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "career_model.joblib")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}. "
            "Please run 'python main.py' first to train the model."
        )
    return load(MODEL_PATH)


def predict_top_careers(skills_list, top_n=3):
    model = load_model()

    skills_string = ", ".join(skills_list)
    probabilities = model.predict_proba([skills_string])[0]
    classes = model.classes_
    top_indices = np.argsort(probabilities)[::-1][:top_n]

    results = []
    for i in top_indices:
        results.append({
            "career": classes[i],
            "probability": round(float(probabilities[i]) * 100, 2)
        })

    return results