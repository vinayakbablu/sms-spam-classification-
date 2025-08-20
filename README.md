
📱 <h1>SMS Spam Classification</h1>

A machine learning project to classify SMS messages as **spam** or **ham (not spam)** using natural language processing (NLP) techniques.

---

## 🚀 Project Overview

Spam messages are a common problem in mobile communication. This project uses a dataset of SMS messages labeled as spam or ham to train a machine learning model that can automatically detect and classify spam messages.

---

## 🧠 Key Features

* Data preprocessing and cleaning (punctuation removal, stopword filtering, etc.)
* Text vectorization using CountVectorizer / TF-IDF
* Training multiple classifiers (e.g., Naive Bayes, Logistic Regression, SVM)
* Model evaluation using accuracy, precision, recall, F1-score
* Optional: Streamlit web app for live message classification

---

## 📂 Project Structure

```bash
sms-spam-classifier/
│
├── data/
│   └── spam.csv                # Raw dataset
│
├── notebooks/
│   └── analysis.ipynb          # Jupyter notebook for EDA and model training
│
├── src/
│   ├── preprocess.py           # Text preprocessing functions
│   ├── train_model.py          # Script to train and save the model
│   └── predict.py              # Script to classify new messages
│
├── app/
│   └── app.py                  # (Optional) Streamlit app
│
├── model/
│   └── spam_classifier.pkl     # Trained model
│
├── README.md                   # Project overview and instructions
└── requirements.txt            # List of dependencies
```

---

## 📊 Dataset

* **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)
* **Size:** \~5,500 messages
* **Labels:** `spam`, `ham`

---

## 🛠️ Installation

1. Clone the repo:

```bash
git clone https://github.com/yourusername/sms-spam-classifier.git
cd sms-spam-classifier
```

2. Create and activate a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🏃‍♂️ Usage

### Train the model

```bash
python src/train_model.py
```

### Predict from command line

```bash
python src/predict.py "Congratulations! You've won a $1000 gift card!"
```

### Run the web app (optional)

```bash
streamlit run app/app.py
```
