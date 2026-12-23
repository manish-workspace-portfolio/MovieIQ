🎬 MovieIQ – Predictive Analytics on Film Success

1. Project Overview

MovieIQ is a predictive analytics project developed to explore whether a movie is likely to succeed using historical movie data, exploratory data analysis, statistical testing and machine learning.

The project combines Python-based data analysis, a Random Forest classification model and an interactive Streamlit dashboard to present analytical findings and movie success predictions.

2. Business Problem

The film industry involves significant financial investment and uncertainty.

A key business question is:

"Will our next film succeed?"

MovieIQ explores how historical movie characteristics and analytical modelling can support this decision.

The application provides data-driven predictions and visual insights. Its results should be treated as decision-support information rather than guaranteed outcomes.

3. Project Objectives

Inspect and understand the movie dataset.

Clean and preprocess the data.

Explore relationships between movie characteristics and success.

Perform statistical hypothesis testing.

Develop a Random Forest predictive model.

Evaluate model performance.

Build an interactive Streamlit dashboard.

Communicate findings and model limitations.

4. Tools and Technologies

Technology

Purpose

Python

Programming and analysis

Pandas

Data manipulation

NumPy

Numerical operations

Matplotlib

Data visualisation

Seaborn

Statistical visualisation

Scikit-learn

Machine learning

Random Forest

Predictive classification

Joblib

Model saving and loading

Jupyter Notebook

Analysis and experimentation

Streamlit

Interactive dashboard

VS Code

Development environment

GitHub

Version control and portfolio

5. Project Workflow

Stage 0 – Project Planning

Defined the project objective, business problem and analytical approach.

Stage 1 – Dataset Inspection and Preparation

Inspected the dataset, examined missing values and numerical characteristics, and prepared the data for analysis.

Stage 2 – Exploratory Data Analysis

Explored movie characteristics and their relationships with movie success through statistical summaries and visualisations.

Stage 3 – Statistical Testing

Performed statistical hypothesis testing to investigate relationships and differences in movie-related variables.

Stage 4 – Predictive Modelling

Developed and evaluated a Random Forest classification model to predict movie success.

Stage 5 – Streamlit Dashboard

Developed an interactive dashboard featuring:

Dataset overview and key metrics.

Genre and minimum vote-average filters.

Exploratory data analysis visualisations.

Statistical test results.

Interactive movie success prediction.

Model performance information and limitations.

6. Project Structure

MovieIQ/
│
├── assets/
│   └── Saved visualisation charts (.png)
│
├── data/
│   ├── raw/
│   │   └── movies.csv
│   │
│   └── processed/
│       └── movies_cleaned.csv
│
├── models/
│   ├── movieiq_random_forest_baseline.joblib
│   ├── movieiq_random_forest_reproducible.joblib
│   ├── model_metadata.json
│   └── reproducible_model_metadata.json
│
├── notebooks/
│   └── 01_MovieIQ_EDA.ipynb
│
├── reports/
│   └── project_answers.md
│
├── src/
│   └── ML_Training.py
│
├── MovieIQ.py
├── MovieIQ_before_dynamic_eda.py
├── requirements.txt
├── README.md
└── .gitignore

7. How to Run the Project

Prerequisites

Python

pip

Git (optional)

Step 1 – Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL

Step 2 – Open the Project Folder

cd MovieIQ

Step 3 – Create a Virtual Environment

python -m venv .venv

Step 4 – Activate the Environment

Windows PowerShell:

.\.venv\Scripts\Activate.ps1

Step 5 – Install Dependencies

python -m pip install -r requirements.txt

Step 6 – Launch the Streamlit Application

python -m streamlit run MovieIQ.py

The application will open in your web browser.

8. Model Performance and Limitations

MovieIQ uses a Random Forest classification approach.

Model evaluation is included in the project, and performance information is presented in the dashboard.

However, predictive results have limitations:

Historical patterns may not represent future movie performance.

Movie success depends on several external factors.

Dataset quality and available features influence predictions.

A model prediction is not a guarantee of commercial success.

Therefore, MovieIQ should be considered an analytical decision-support tool rather than a replacement for business judgement.

9. Key Learning Outcomes

Through this project, I developed practical experience in:

Data cleaning and preprocessing.

Exploratory Data Analysis.

Statistical hypothesis testing.

Machine learning classification.

Model evaluation.

Python project organisation.

Interactive dashboard development.

Communicating analytical findings and limitations.

10. Conclusion

MovieIQ demonstrates an end-to-end predictive analytics workflow, from raw dataset inspection to an interactive machine learning dashboard.

It illustrates how data analysis and predictive modelling can help explore business questions and support more informed decision-making in the film industry.

Project: MovieIQ – Predictive Analytics on Film Success
Primary Technologies: Python, Pandas, NumPy, Scikit-learn and Streamlit
Project Category: Data Analytics and Predictive Modelling
