# 🔍 Quora Duplicate Question Detection

An NLP-based Machine Learning application that identifies whether two questions have the same or similar meaning.

The project uses **TF-IDF Vectorization, similarity-based feature engineering, and Logistic Regression** to classify question pairs as duplicate or non-duplicate.

## 🚀 Project Overview

Online platforms like Quora receive thousands of questions every day. Many questions express the same intent but use different words.

Duplicate questions create redundant content and make information retrieval difficult.

This project aims to solve this problem by building a Machine Learning classification system that predicts whether two given questions are semantically similar.

## ✨ Features

- Detects duplicate and non-duplicate question pairs.
- Text representation using TF-IDF.
- Similarity-based feature engineering.
- Token Sort Ratio and Token Set Ratio.
- Logistic Regression classification model.
- Duplicate probability prediction.
- Interactive web application built with Streamlit.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| NLP | TF-IDF |
| Feature Engineering | RapidFuzz |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Web Framework | Streamlit |
| Model Persistence | Joblib |

## 🧠 Machine Learning Workflow

1. **Data Collection:** Load the Quora Question Pairs dataset.
2. **Data Exploration:** Analyze duplicate and non-duplicate question distributions.
3. **Preprocessing:** Handle missing question pairs.
4. **Feature Engineering:** Extract question length, word count, common words, and similarity scores.
5. **Text Representation:** Convert questions into numerical vectors using TF-IDF.
6. **Model Training:** Train a Logistic Regression classifier.
7. **Evaluation:** Evaluate using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
8. **Deployment:** Build an interactive application using Streamlit.

## 📊 Dataset

The project uses the Quora Question Pairs dataset.

Dataset source: [Hugging Face – Quora Question Pairs](https://huggingface.co/datasets/Heliosoph/Quora-Question-Pairs)

The current implementation uses a sample of **30,000 question pairs** for model development and experimentation.

## 📁 Project Structure

```text
quora-duplicate-detection/
│
├── app.py
├── quora_model.pkl
├── tfidf.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/APMahajan/quora-duplicate-question-detection.git
```

### 2. Navigate to the project directory

```bash
cd quora-duplicate-question-detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

For reliable model loading, use the same Scikit-learn version used when training the saved model.

### 5. Run the application

```bash
python -m streamlit run app.py
```

The application will open at:

```text
http://localhost:8501
```

## 💻 Application Usage

1. Open the Streamlit application.
2. Enter the first question.
3. Enter the second question.
4. Click **Check Duplicate**.
5. View the prediction and duplicate probability.

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

*Actual evaluation results should be added after running the model evaluation notebook.*

## 🔮 Future Improvements

- Experiment with advanced NLP models such as Word2Vec and Sentence-BERT.
- Improve semantic similarity detection.
- Compare Logistic Regression with other classification algorithms.
- Deploy the application using Streamlit Community Cloud.
- Improve performance using larger datasets.


## 🌐 Live Demo

**Try the application here:**

[🚀 Quora Duplicate Question Detection – Live App](https://quora-duplicate-detection-app4z5gnjbntvwic5hwwowf.streamlit.app/)

The application allows users to enter two questions and check whether they are likely to be duplicates using a trained Machine Learning model.


## 👨‍💻 Author

**Atul Mahajan**

GitHub: [@APMahajan](https://github.com/APMahajan)

---

⭐ If you find this project useful, consider giving it a star!

**Built with Python, NLP, and Machine Learning.**
