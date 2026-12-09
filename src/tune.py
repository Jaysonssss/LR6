import joblib
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV

from train import MODELS, logistic, make_pipeline, split_data

x_train, x_test, y_train, y_test = split_data()
search = GridSearchCV(
    make_pipeline(logistic()),
    {"clf__C": [0.1, 1, 10], "tfidf__ngram_range": [(1, 1), (1, 2)]},
    scoring="f1_macro", cv=5,
)
search.fit(x_train, y_train)
for params, score in zip(search.cv_results_["params"],
                         search.cv_results_["mean_test_score"]):
    print(params["clf__C"], params["tfidf__ngram_range"], f"{score:.4f}")
print("Лучшие параметры:", search.best_params_)
print("Тестовый F1:", f1_score(y_test, search.predict(x_test), average="macro"))
MODELS.mkdir(exist_ok=True)
joblib.dump(search.best_estimator_, MODELS / "sentiment_tuned.joblib")
