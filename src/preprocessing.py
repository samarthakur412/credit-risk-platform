"""
Shared preprocessing pipeline.

Used by src/train.py at fit-time and by api/inference.py at serving-time
(via the pickled ColumnTransformer) so that offline training and online
inference are guaranteed to apply an identical transform — a common source
of train/serve skew when the two are implemented separately.
"""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src import config


def _make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("onehot", _make_ohe())])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, config.NUMERIC_FEATURES),
            ("cat", categorical_pipe, config.CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    cat_encoder = preprocessor.named_transformers_["cat"]["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(config.CATEGORICAL_FEATURES))
    return list(config.NUMERIC_FEATURES) + cat_names
