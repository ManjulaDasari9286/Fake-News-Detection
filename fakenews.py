import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tkinter import Tk
from tkinter.filedialog import askopenfilename
import os

# --- Step 1: Load CSV dynamically ---
Tk().withdraw()
file_path = askopenfilename(title="Select your CSV file", filetypes=[("CSV files", "*.csv")])

if file_path:
    print(f"✅ File selected: {file_path}")
    df = pd.read_csv(file_path)
else:
    print("⚠ No file selected. Generating sample CSV...")
    data = {
        "Text": [
            "Breaking news: Stock market crashes",
            "Local man wins lottery",
            "Celebrity caught in scandal",
            "Scientists discover new species",
            "Fake news spreads online quickly",
            "Government announces new policy",
            "Hoax about virus goes viral",
            "Sports team wins championship"
        ],
        "Label": ["Fake", "Real", "Fake", "Real", "Fake", "Real", "Fake", "Real"]
    }
    df = pd.DataFrame(data)
    csv_path = os.path.join(os.getcwd(), "sample_fakenews.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ Sample CSV saved at: {csv_path}")

# --- Step 2: Prepare data ---
if "Text" not in df.columns or "Label" not in df.columns:
    print("❌ CSV must have 'Text' and 'Label' columns")
    exit()

X = df["Text"]
y = df["Label"]

# Split into training and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Vectorize text
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- Step 3: Train model ---
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# --- Step 4: Test model on the test set ---
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy on test set: {accuracy*100:.2f}%")

# --- Step 5: Predict on new news (ask user input) ---
while True:
    news_text = input("\nEnter news text to check if it's Fake or Real (type 'exit' to quit):\n")
    if news_text.lower() == 'exit':
        break
    news_vec = vectorizer.transform([news_text])
    prediction = model.predict(news_vec)[0]
    print(f"➡ Prediction: {prediction}")
