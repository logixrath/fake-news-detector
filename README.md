# Fake News Detector

## Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify news articles as Real or Fake.

The model was trained on a labeled dataset of real and fake news articles using TF-IDF feature extraction and supervised learning algorithms.

## Features

- Text preprocessing and cleaning
- TF-IDF vectorization
- Naive Bayes classification
- Logistic Regression classification
- Model comparison and evaluation
- Model serialization using Pickle

## Dataset

The dataset contains labeled news articles divided into:

- Fake News
- Real News

Each article includes textual content used for classification.

## Results

| Model | Accuracy |
|---------|---------|
| Naive Bayes | 94.69% |
| Logistic Regression | 98.56% |

Logistic Regression achieved the highest accuracy and was selected as the final model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- Jupyter Notebook
- Matplotlib

## Project Structure

fake-news-detector/
├── data/
├── notebooks/
├── src/
├── models/
├── README.md
└── requirements.txt

## Future Improvements

- Streamlit web application
- BERT-based classifier
- Real-time news article classification
- Deployment to cloud platforms