import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.dataset_v2 import DATA, load_rows
from inferx.classifiers_v2 import LINEAR_ID, TOKEN, LinearArtifact, LinearClassifier, normalize

SEED = 73
C = 4.0
MAX_ITER = 1000
MODEL = Path("artifacts/tfidf-logreg-v1.json")


def fit(path: Path) -> LinearArtifact:
    rows, checksum = load_rows(path)
    texts = [normalize(row.message) for row in rows]
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=TOKEN.pattern,
        ngram_range=(1, 2),
        norm="l2",
        smooth_idf=True,
        sublinear_tf=False,
    )
    features = vectorizer.fit_transform(texts)
    classifier = LogisticRegression(C=C, max_iter=MAX_ITER, random_state=SEED)
    classifier.fit(features, [row.label.value for row in rows])
    artifact = LinearArtifact(
        classifier_id=LINEAR_ID,
        training_sha256=checksum,
        sklearn_version=version("scikit-learn"),
        labels=tuple(classifier.classes_.tolist()),
        features=tuple(vectorizer.get_feature_names_out().tolist()),
        idf=tuple(vectorizer.idf_.tolist()),
        coefficients=tuple(tuple(row) for row in classifier.coef_.tolist()),
        intercepts=tuple(classifier.intercept_.tolist()),
    )
    serving = LinearClassifier(artifact)
    for text, expected in zip(texts, classifier.decision_function(features).tolist(), strict=True):
        actual = serving.logits(text)
        if actual is None:  # The serving policy abstains on empty feature vectors.
            continue
        if not all(
            math.isclose(a, b, abs_tol=1e-10) for a, b in zip(actual, expected, strict=True)
        ):
            raise ValueError("Serving logits differ from fitted scikit-learn model")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CX-003 linear classifier")
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    started = perf_counter()
    artifact = fit(DATA / "train.jsonl")
    seconds = perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((artifact.model_dump_json() + "\n").encode())
    print(
        json.dumps(
            {
                "training_seconds": seconds,
                "features": len(artifact.features),
                "artifact_bytes": args.output.stat().st_size,
                "training_sha256": artifact.training_sha256,
                "scikit_learn": artifact.sklearn_version,
                "seed": SEED,
                "C": C,
                "max_iter": MAX_ITER,
            }
        )
    )


if __name__ == "__main__":
    main()
