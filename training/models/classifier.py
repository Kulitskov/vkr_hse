from dataclasses import dataclass


@dataclass
class TrainedCategorizer:
    pipeline: object = None

    @classmethod
    def train(cls, texts, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000)),
                ("clf", LogisticRegression(max_iter=1000, n_jobs=-1)),
            ]
        )
        pipe.fit(texts, labels)
        return cls(pipeline=pipe)

    def predict(self, texts):
        assert self.pipeline is not None, "Categorizer not trained / not loaded."
        return list(self.pipeline.predict(texts))

    def save(self, path):
        import joblib

        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path):
        import joblib

        return cls(pipeline=joblib.load(path))
