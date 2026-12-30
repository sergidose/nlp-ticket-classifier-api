import json
import sys

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ticket_classifier import cli, data, train
from ticket_classifier.api import create_app
from ticket_classifier.model import calibration_error, choose_threshold

PHRASES = {
    "card": ["my card is lost", "where is my new card", "the card does not work", "block my card"],
    "refund": ["i want a refund", "refund not received", "give my money back", "refund is late"],
    "login": ["cannot log in", "forgot my password", "login code missing", "password is wrong"],
}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    rows = [
        {"text": f"{start} {phrase}", "category": label}
        for label, phrases in PHRASES.items()
        for phrase in phrases
        for start in ("hello", "please help", "hi there", "urgent", "good morning")
    ]
    frame = pd.DataFrame(rows)
    folder = tmp_path_factory.mktemp("model")
    train.save(train.train(frame, frame, target=0.9), folder)
    return folder


@pytest.fixture(scope="module")
def client(trained):
    with TestClient(create_app(trained)) as client:
        yield client


def test_predicts_and_keeps_order(client):
    texts = ["i lost my card", "i want my money back", "i forgot the password"]
    body = client.post("/predict", json={"texts": texts}).json()
    assert [p["intent"] for p in body] == ["card", "refund", "login"]
    assert all(len(p["alternatives"]) == 2 for p in body)


def test_unknown_text_goes_to_a_person(client):
    prediction = client.post("/predict", json={"texts": ["zzz qqq 12345"]}).json()[0]
    assert prediction["needs_person"] is True


@pytest.mark.parametrize(
    "body",
    [{"texts": []}, {"texts": ["   "]}, {"texts": ["x" * 2001]}, {"texts": ["a"] * 101}, {}],
    ids=["none", "blank", "too-long", "too-many", "missing"],
)
def test_bad_input_is_refused(client, body):
    assert client.post("/predict", json=body).status_code == 422


def test_app_does_not_start_without_a_model(tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(tmp_path)):
        pass


def test_model_from_another_sklearn_is_refused(trained, tmp_path):
    info = json.loads((trained / "info.json").read_text())
    (tmp_path / "info.json").write_text(json.dumps({**info, "sklearn": "0.1"}))
    with pytest.raises(RuntimeError, match="train it again"):
        train.load(tmp_path)


def test_threshold_reaches_the_target():
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, True, False, True, False])
    assert choose_threshold(confidence, correct, 1.0) == 0.8
    assert choose_threshold(confidence, correct, 0.75) == 0.6
    assert choose_threshold(confidence, ~correct, 0.99) > 1


def test_threshold_does_not_split_equal_confidences():
    confidence = np.array([0.9, 0.5, 0.5])
    correct = np.array([True, True, False])
    assert choose_threshold(confidence, correct, 1.0) == 0.9


def test_calibration_error():
    assert calibration_error(np.array([1.0, 1.0]), np.array([True, True])) == 0
    assert calibration_error(np.array([1.0, 1.0]), np.array([True, False])) == 0.5


def write(path, rows, header="text,category"):
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_messages_shared_with_test_leave_train(tmp_path):
    rows = [f"{label} question {i},{label}" for label in "ab" for i in range(12)]
    source = write(tmp_path / "train.csv", [*rows, "A question 1!!,a"])
    test = write(tmp_path / "test.csv", ["b QUESTION 3?,b"])
    kept, _ = data.load(source, test)
    assert len(kept) == 23


def test_own_data_in_spanish(tmp_path, monkeypatch, capsys):
    rows = [
        f"{inicio} {frase},{tema}"
        for tema, frases in {
            "envio": ["mi pedido no ha llegado", "el paquete llegó roto", "cuándo llega el envío"],
            "factura": ["la factura está mal", "me han cobrado dos veces", "quiero la factura"],
        }.items()
        for frase in frases
        for inicio in ("hola", "buenas", "por favor", "urgente", "oiga", "perdone")
    ]
    write(tmp_path / "tickets.csv", rows, "mensaje,tema")
    monkeypatch.chdir(tmp_path)
    command = ["x", "train", "--csv", "tickets.csv", "--text-column", "mensaje"]
    monkeypatch.setattr(sys, "argv", command)
    assert cli.main() == 1
    assert "no column category" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [*command, "--label-column", "tema"])
    assert cli.main() == 0
    with TestClient(create_app(tmp_path / "models")) as client:
        body = client.post("/predict", json={"texts": ["el pedido no llegó"]}).json()
    assert body[0]["intent"] == "envio"


def test_small_categories_are_named(tmp_path):
    source = write(tmp_path / "a.csv", [f"m{i},big" for i in range(20)] + ["x,tiny"])
    with pytest.raises(data.DataError, match=r"tiny \(1\)"):
        data.load(source, None)


def test_api_key_and_metrics(trained, monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret")
    with TestClient(create_app(trained)) as client:
        body = {"texts": ["zzz qqq"]}
        assert client.post("/predict", json=body).status_code == 401
        good = client.post("/predict", json=body, headers={"X-API-Key": "secret"})
        assert good.status_code == 200
        assert 'messages_total{needs_person="true"} 1.0' in client.get("/metrics").text


def test_changed_download_is_refused(tmp_path, monkeypatch):
    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"text,category\n"

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: Fake())
    with pytest.raises(ValueError, match="checksum"):
        data.download(tmp_path)
    assert not (tmp_path / "train.csv").exists()
