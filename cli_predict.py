#!/usr/bin/env python3
"""
Career Recommendation Prediction Script

Usage:
    python predict.py "python, machine learning, data analysis"
"""

import sys
import argparse
from src.predict import predict_top_careers


def main():
    parser = argparse.ArgumentParser(
        description="Predict career recommendations based on skills"
    )
    parser.add_argument(
        "skills",
        help="Comma-separated list of skills (e.g. 'python, machine learning')"
    )
    parser.add_argument(
        "--top",
        type=int,
        default=3,
        help="Number of top recommendations to show"
    )

    args = parser.parse_args()

    skills_list = [skill.strip() for skill in args.skills.split(",") if skill.strip()]

    if not skills_list:
        print("Error: Please provide at least one skill.")
        sys.exit(1)

    try:
        recommendations = predict_top_careers(skills_list, top_n=args.top)

        print(f"\nCareer recommendations for: {', '.join(skills_list)}")
        print("-" * 50)

        for i, rec in enumerate(recommendations, start=1):
            print(f"{i}. {rec['career'].title()} ({rec['probability']:.1f}%)")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()