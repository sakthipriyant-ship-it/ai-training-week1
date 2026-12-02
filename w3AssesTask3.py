
import re
import numpy as np
import pandas as pd
import gensim.downloader as api
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

categories = ['sci.space', 'rec.sport.baseball', 'comp.graphics', 'talk.politics.misc']
newsgroups = fetch_20newsgroups(subset='train', categories=categories, remove=('headers', 'footers', 'quotes'))

texts, labels = [], []
for text, label in zip(newsgroups.data, newsgroups.target):
    if len(text.strip()) > 30:
        texts.append(text)
        labels.append(label)
    if len(texts) == 600:
        break

target_names = newsgroups.target_names

def clean_and_tokenize(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.split()

tokenized_texts = [clean_and_tokenize(t) for t in texts]
cleaned_texts = [" ".join(tokens) for tokens in tokenized_texts]

X_train_text, X_test_text, X_train_tok, X_test_tok, y_train, y_test = train_test_split(
    cleaned_texts, tokenized_texts, labels, test_size=0.2, random_state=42, stratify=labels
)

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

clf_tfidf = LogisticRegression(max_iter=1000, random_state=42)
clf_tfidf.fit(X_train_tfidf, y_train)

y_pred_tfidf = clf_tfidf.predict(X_test_tfidf)
acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
f1_tfidf = f1_score(y_test, y_pred_tfidf, average='macro')

print(f"TF-IDF Accuracy: {acc_tfidf:.4f}")
print(f"TF-IDF Macro F1: {f1_tfidf:.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_tfidf))

print("\nTop 10 Most Important Words per Class:")
feature_names = np.array(tfidf.get_feature_names_out())
for idx, class_name in enumerate(target_names):
    top10_indices = np.argsort(clf_tfidf.coef_[idx])[-10:][::-1]
    top10_words = feature_names[top10_indices]
    print(f"{class_name}: {', '.join(top10_words)}")

glove = api.load("glove-wiki-gigaword-50")

for word in ["space", "computer"]:
    similar = glove.most_similar(word, topn=5)
    print(f"\n5 nearest to '{word}': {[w for w, _ in similar]}")

analogy_result = glove.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)
print(f"\nAnalogy (king - man + woman) -> {analogy_result[0][0]}")

def get_sentence_vector(tokens, model, vector_size=50):
    valid_vectors = [model[word] for word in tokens if word in model]
    if not valid_vectors:
        return np.zeros(vector_size)
    return np.mean(valid_vectors, axis=0)

X_train_glove = np.array([get_sentence_vector(toks, glove, 50) for toks in X_train_tok])
X_test_glove = np.array([get_sentence_vector(toks, glove, 50) for toks in X_test_tok])

clf_glove = LogisticRegression(max_iter=1000, random_state=42)
clf_glove.fit(X_train_glove, y_train)

y_pred_glove = clf_glove.predict(X_test_glove)
acc_glove = accuracy_score(y_test, y_pred_glove)
f1_glove = f1_score(y_test, y_pred_glove, average='macro')

comparison_df = pd.DataFrame({
    "Features": ["TF-IDF", "Averaged GloVe"],
    "Accuracy": [round(acc_tfidf, 4), round(acc_glove, 4)],
    "Macro F1": [round(f1_tfidf, 4), round(f1_glove, 4)]
})
print("\nComparison:")
print(comparison_df.to_string(index=False))