import pytest
from sklearn.metrics import f1_score

from train import load_data, train_model


@pytest.fixture(scope="module")
def prepared():
    X_train, X_test, y_train, y_test = load_data()
    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)
    return X_train, X_test, y_train, y_test, y_pred


def test_data_shape(prepared):
    X_train, X_test, *_ = prepared
    assert X_train.shape[1] == 5
    assert len(X_train) + len(X_test) == 10000


def test_no_missing_values(prepared):
    X_train, X_test, y_train, y_test, _ = prepared
    assert X_train.isnull().sum().sum() == 0
    assert X_test.isnull().sum().sum() == 0
    assert y_train.isnull().sum() == 0
    assert y_test.isnull().sum() == 0


def test_predictions(prepared):
    _, _, _, y_test, y_pred = prepared
    assert len(y_pred) == len(y_test)
    assert set(y_pred).issubset({0, 1})


def test_f1_score(prepared):
    _, _, _, y_test, y_pred = prepared
    assert f1_score(y_test, y_pred) >= 0.70
