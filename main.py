import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from joblib import dump
from collections import Counter

from src.pipeline import create_pipeline


# -----------------------------
# 1 Load dataset
# -----------------------------
df = pd.read_excel("data/Career Dataset.xlsx")

# rename columns
df.columns = ["career", "skills"]

# remove empty rows
df = df.dropna()


# -----------------------------
# 2 Clean career labels
# -----------------------------
df["career"] = df["career"].str.strip().str.lower()

# merge similar careers
df["career"] = df["career"].replace({
    "development": "software development and engineering"
})

print("\nCareer distribution:\n")
print(df["career"].value_counts())


# -----------------------------
# 3 Clean skills column
# -----------------------------
df["skills"] = df["skills"].str.lower()

# convert skills text to list
df["skills"] = df["skills"].apply(
    lambda x: [skill.strip() for skill in x.split(",") if skill.strip() != ""]
)


# -----------------------------
# 4 Normalize similar skills
# -----------------------------
skill_map = {
    "cyber security": "cybersecurity",
    "block chain": "blockchain",
    "data analysis & visualization": "data analysis and visualization",
    "data analysis andvisualization": "data analysis and visualization",
    "mobile app develop": "mobile app development",
    "android app develop": "android app development",
}

df["skills"] = df["skills"].apply(
    lambda skills: [skill_map.get(s, s) for s in skills]
)


# -----------------------------
# 5 Count skill frequencies
# -----------------------------
all_skills = [skill for sublist in df["skills"] for skill in sublist]

skill_counts = Counter(all_skills)

print("\nTotal unique skills:", len(skill_counts))

print("\nTop 20 most common skills:\n")
for skill, count in skill_counts.most_common(20):
    print(skill, ":", count)


# -----------------------------
# 6 Remove rare skills
# -----------------------------
common_skills = {
    skill for skill, count in skill_counts.items()
    if count >= 10
}

df["skills"] = df["skills"].apply(
    lambda skills: [s for s in skills if s in common_skills]
)

print("\nRemaining unique skills:", len(common_skills))

print("\nList of remaining skills:\n")
print(sorted(common_skills))

# remove rows with no skills
df = df[df["skills"].map(len) > 0]

print("\nDataset size after cleaning:", len(df))


# -----------------------------
# 7 Convert skills list → text
# -----------------------------
df["skills"] = df["skills"].apply(
    lambda x: ", ".join(x)
)


# -----------------------------
# 8 Prepare ML data
# -----------------------------
X = df["skills"]
y = df["career"]


# -----------------------------
# 9 Train / test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# 10 Create pipeline
# -----------------------------
pipeline = create_pipeline()


# -----------------------------
# 11 Cross Validation
# -----------------------------
print("\nRunning Cross Validation...")

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("Cross Validation Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())


# -----------------------------
# 12 Train model
# -----------------------------
print("\nTraining model...")
pipeline.fit(X_train, y_train)

vectorizer = pipeline.named_steps["tfidf"]

print("\nTF-IDF Vocabulary Size:", len(vectorizer.vocabulary_))


# -----------------------------
# 13 Predict
# -----------------------------
y_pred = pipeline.predict(X_test)


# -----------------------------
# 14 Evaluate
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -----------------------------
# 15 Confusion Matrix
# -----------------------------
print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# -----------------------------
# 16 Feature Importance
# -----------------------------
print("\nTop Important Features:")

vectorizer = pipeline.named_steps["tfidf"]
model = pipeline.named_steps["classifier"]

feature_names = vectorizer.get_feature_names_out()
importances = model.feature_importances_

indices = importances.argsort()[-10:]

for i in indices:
    print(feature_names[i], ":", importances[i])


# -----------------------------
# 17 Save model
# -----------------------------
dump(pipeline, "models/career_model.joblib")

print("\nModel saved successfully.")