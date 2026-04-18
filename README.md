# AI-Powered Career Recommendation System

A machine learning project that recommends suitable career paths based on user skills using natural language processing and classification algorithms.

## Overview

This project implements a career recommendation system that analyzes user skills and suggests appropriate career fields. The system uses TF-IDF vectorization to process skill descriptions and a Random Forest classifier to predict career recommendations with probability scores.

## Features

- **Data Preprocessing**: Clean and normalize career and skills data
- **Feature Engineering**: TF-IDF vectorization for text processing
- **Machine Learning**: Random Forest classification model
- **Career Prediction**: Predict top career recommendations with confidence scores
- **Modular Architecture**: Well-organized code structure for maintainability

## Project Structure

```
├── data/                    # Dataset directory
│   └── Career Dataset.xlsx  # Raw career and skills data
├── models/                  # Trained model storage
│   └── career_model.joblib  # Serialized ML model
├── notebooks/               # Jupyter notebooks for exploration
│   ├── DataPreprocessing.ipynb
│   └── eda_and_model.ipynb
├── src/                     # Source code modules
│   ├── __init__.py
│   ├── model.py            # ML model configuration
│   ├── pipeline.py         # ML pipeline setup
│   ├── predict.py          # Prediction functions
│   └── preprocessing.py    # Text preprocessing utilities
├── main.py                 # Main training script
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── .gitignore             # Git ignore rules
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/elnorailyosjonovna-lgtm/career-recommendation-system
cd career-recommendation-system
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the main training script to preprocess data and train the model:

```bash
python main.py
```

This will:
- Load and clean the dataset
- Perform exploratory data analysis
- Train the ML model with cross-validation
- Save the trained model to `models/career_model.joblib`

### Making Predictions

Use the command-line prediction script:

```bash
python predict.py "python, machine learning, data analysis"
```

Or use the prediction module in Python:

```python
from src.predict import predict_top_careers

# Example skills
skills = ["python", "machine learning", "data analysis"]
recommendations = predict_top_careers(skills, top_n=3)

for rec in recommendations:
    print(f"{rec['career']}: {rec['probability']}%")
```

## Dataset

The project uses a career dataset containing:
- Career fields (target variable)
- Associated skills (features)

The dataset is preprocessed to handle:
- Missing values
- Text normalization
- Skill deduplication
- Rare skill filtering

## Model Details

- **Vectorizer**: TF-IDF with English stop words
- **Classifier**: Random Forest (300 estimators, max depth 20)
- **Evaluation**: Cross-validation and test set accuracy

## Dependencies

- pandas: Data manipulation
- scikit-learn: Machine learning algorithms
- joblib: Model serialization
- numpy: Numerical computations
- openpyxl: Excel file reading

## Development

### Running Notebooks

The `notebooks/` directory contains Jupyter notebooks for:
- Data preprocessing exploration
- EDA and model development

### Code Quality

- Modular code structure in `src/`
- Type hints and documentation
- Reproducible results with fixed random seeds

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

