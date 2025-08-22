import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Download stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords

# Step 2: Load Dataset
df = pd.read_csv('IMDb_Unseen_Reviews.csv')

# Rename columns for easier handling
df.rename(columns={"Review Text": "review", "IMDb Rating": "rating"}, inplace=True)

# Step 3: EDA
print("Dataset Info:")
print(df.info())
print("\nFirst 5 Rows:")
print(df.head())

# Remove duplicates based on review text
df.drop_duplicates(subset='review', inplace=True)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Create sentiment label: rating >= 7 => positive (1), else negative (0)
df['sentiment'] = df['rating'].apply(lambda x: 1 if x >= 7 else 0)

# Sentiment distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df, x='sentiment')
plt.title("Sentiment Distribution")
plt.show()

plt.figure(figsize=(5,5))
df['sentiment'].value_counts().plot.pie(autopct="%.2f%%", colors=["skyblue","lightcoral"], labels=['Positive','Negative'])
plt.title("Sentiment Proportion")
plt.show()

# Step 4: Data Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # remove punctuation/special chars
    text = text.lower()                       # lowercase
    text = text.split()                       # tokenize
    text = [word for word in text if word not in stop_words]  # remove stopwords
    return ' '.join(text)

# Apply preprocessing
df['cleaned_review'] = df['review'].astype(str).apply(preprocess_text)

# Step 5: Train-test split
X = df['cleaned_review']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Step 6: TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 7: Train Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 8: Evaluation
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative','Positive'], yticklabels=['Negative','Positive'])
plt.title("Confusion Matrix")
plt.show()

# Step 9: Important Words
feature_names = np.array(vectorizer.get_feature_names_out())
log_prob = model.feature_log_prob_

# Top words for positive reviews
pos_top10 = feature_names[np.argsort(log_prob[1])[-10:]]
print("Top Positive Words:", pos_top10)

# Top words for negative reviews
neg_top10 = feature_names[np.argsort(log_prob[0])[-10:]]
print("Top Negative Words:", neg_top10)

# Step 10: Save Model and Vectorizer
with open("sentiment_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
