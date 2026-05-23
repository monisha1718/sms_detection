import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
data = pd.read_csv(
    "spam.csv",
    encoding="latin-1"
)
data = data.iloc[:, :2]
data.columns = ["label", "message"]
data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})
X = data["message"]
y = data["label"]
vectorizer = CountVectorizer(
    stop_words="english"
)
X = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)
print("\nAccuracy :", accuracy)
print("\nClassification Report\n")
print(classification_report(y_test, pred))
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5,4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples"
)
plt.title("Spam Detection Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
spam_count = data["label"].value_counts()
plt.figure(figsize=(5,5))
plt.pie(
    spam_count,
    labels=["Ham", "Spam"],
    autopct="%1.1f%%"
)
plt.title("Spam vs Ham Messages")
plt.show()
while True:
    msg = input(
        "\nEnter SMS Message (type exit): "
    )
    if msg.lower() == "exit":
        print("Program Ended")
        break
    msg_vec = vectorizer.transform([msg])
    result = model.predict(msg_vec)[0]
    if result == 1:
        print("🚫 Spam Message")
    else:
        print("✅ Legitimate Message")