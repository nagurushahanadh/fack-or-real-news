import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

# Optional: download NLTK resources if needed
# nltk.download('punkt')
# nltk.download('stopwords')

# Load dataset
df = pd.read_csv("dataset.csv").dropna()
df['label'] = df['label'].str.upper()  # ensure consistency

# Features and labels
X = df['text']
y = df['label']

# Vectorize text
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vectorized = vectorizer.fit_transform(X)

# Split data (optional if you want to save and use full dataset)
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized, y, test_size=0.2, random_state=42
)

# Train Logistic Regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Save the model and vectorizer for future use
joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

# -------- Fake News Detection Loop --------
print("\n===== Fake News Detection System =====")

while True:
    user_input = input("\nEnter news text (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break

    # Transform input text
    input_vector = vectorizer.transform([user_input])
    prediction = model.predict(input_vector)[0]

    # Display output
    print("\nNews Text:", user_input)
    if prediction == "FAKE":
        print("Prediction: ❌ Fake News")
    else:
        print("Prediction: ✅ Real News")
