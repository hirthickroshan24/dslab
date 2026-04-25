# Import what we need
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. LOAD DATA
data = pd.read_csv("/content/data/The Climate Change Twitter Dataset.csv")
data = data[['topic', 'stance']].dropna()

# 2. CLEAN TEXT (remove symbols, make lowercase)
def clean(text):
    text = str(text).lower()  # make lowercase
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # keep only letters and spaces
    return text

data['clean_text'] = data['topic'].apply(clean)

# 3. CONVERT LABELS TO NUMBERS (believer=0, neutral=1, denier=2)
encoder = LabelEncoder()
data['label'] = encoder.fit_transform(data['stance'])
# 4. CONVERT TEXT TO NUMBERS (TF-IDF)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean_text'])  # features (tweets as numbers)
y = data['label']  # target (stance numbers)

# 5. SPLIT DATA (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# 6. TRAIN MODEL
model = LogisticRegression()
model.fit(X_train, y_train)
# 7. CHECK ACCURACY
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# 8. PREDICT NEW TWEET
new_tweet = ["climate change is real and dangerous"]
new_clean = clean(new_tweet[0])
new_vector = vectorizer.transform([new_clean])
prediction_num = model.predict(new_vector)[0]
prediction_label = encoder.inverse_transform([prediction_num])[0]

print(f"\nTweet: {new_tweet[0]}")
print(f"Prediction: {prediction_label}")