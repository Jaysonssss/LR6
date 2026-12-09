from time import perf_counter

from sklearn.metrics import precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from train import logistic, make_pipeline, split_data

x_train, x_test, y_train, y_test = split_data()
print("Модель Precision Recall F1 Время_с")
for classifier in (logistic(), LinearSVC(random_state=42), MultinomialNB()):
    model = make_pipeline(classifier)
    start = perf_counter()
    model.fit(x_train, y_train)
    elapsed = perf_counter() - start
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, model.predict(x_test), average="macro",
    )
    print(type(classifier).__name__, f"{precision:.4f}", f"{recall:.4f}",
          f"{f1:.4f}", f"{elapsed:.5f}")
