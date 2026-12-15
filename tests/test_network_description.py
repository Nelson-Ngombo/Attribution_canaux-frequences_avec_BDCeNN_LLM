"""Tests de la lecture d'une description de réseau (sans appel au LLM)."""

import json

import pytest

from dashboard import network_description as nd

TEXT = ("Un opérateur dispose de 5 fréquences pour couvrir un quartier dense de 42 antennes, "
        "sur une zone de 120 mètres de côté, avec une portée d'interférence de 45 mètres.")


def _summary(values):
    return {key: (item.value, item.origin) for key, item in values.items()}


def _item(value, origin, evidence):
    return {"value": value, "origin": origin, "evidence": evidence}


def test_local_reading_ignores_order():
    values = nd.build_values(nd.read_locally(TEXT), TEXT)
    assert _summary(values) == {"N": (42, "read"), "K": (5, "read"),
                                "area": (120, "read"), "threshold": (45, "read")}


@pytest.mark.parametrize("text, key, expected", [
    ("Douze stations et trois canaux", "N", 12),
    ("Douze stations et trois canaux", "K", 3),
    ("Zone de 0,3 km, 20 cellules", "area", 300),
    ("Un terrain de 200 m sur 200 m", "area", 200),
    ("rayon d'interférence de 60 m", "threshold", 60),
    ("8 canaux disponibles pour 100 petites cellules", "N", 100),
])
def test_local_reading_variants(text, key, expected):
    assert nd.build_values(nd.read_locally(text), text)[key].value == expected


def test_invented_value_is_replaced_by_default():
    raw = {"N": _item(42, "explicit", "42 antennes"), "K": _item(9, "explicit", "5 fréquences"),
           "area": _item(250, "explicit", "zone de 250 mètres"), "threshold": _item(None, "absent", "")}
    values = nd.build_values(raw, TEXT)
    assert _summary(values) == {"N": (42, "read"), "K": (4, "default"),
                                "area": (150, "default"), "threshold": (35, "default")}


def test_inferred_value_needs_a_quote_from_the_text():
    assert nd.build_values({"threshold": _item(70, "inferred", "dense")}, TEXT)["threshold"].origin == "inferred"
    assert nd.build_values({"area": _item(300, "inferred", "rural")}, TEXT)["area"].origin == "default"


def test_out_of_range_value_is_bounded_and_reported():
    text = "Un réseau de 350 antennes"
    item = nd.build_values(nd.read_locally(text), text)["N"]
    assert item.value == 200 and "350" in item.note


@pytest.mark.parametrize("value", ["abc", None, float("nan"), float("inf"), [], {}])
def test_malformed_value_never_raises(value):
    assert nd.build_values({"N": _item(value, "explicit", "42 antennes")}, TEXT)["N"].origin == "default"


def test_response_parsing():
    payload = {"N": _item(42, "explicit", "42 antennes")}
    assert nd.parse_response("```json\n" + json.dumps(payload) + "\n```") == payload
    assert nd.parse_response("Voici {le résultat} : " + json.dumps(payload)) == payload
    assert nd.parse_response("aucun objet") is None
    assert nd.parse_response('{"autre": 1}') is None


def test_unrelated_text_recognizes_nothing():
    text = "Bonjour, quel temps fait-il aujourd'hui ?"
    assert nd.Extraction(nd.build_values(nd.read_locally(text), text)).recognized == 0
