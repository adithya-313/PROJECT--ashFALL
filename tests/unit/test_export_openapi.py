# File: tests/unit/test_export_openapi.py
# Purpose: Proves the OpenAPI export contains the routes the frontend generates types from, and that writing the
# documents twice gives byte-identical files.
#
# HOW: evaluation/ is an importable package, so the module is imported by name. The functions are called directly,
# which is the same code `py -3.12 -m evaluation.export_openapi` runs.

from pathlib import Path

from evaluation import export_openapi


def test_engine_document_contains_the_console_routes() -> None:
    """The engine document describes the console model and bank routes the frontend types need."""
    document = export_openapi.build_engine_document()

    assert "/v1/console/model" in document["paths"]
    assert "/v1/console/banks" in document["paths"]


def test_testbed_document_contains_the_showcase_route() -> None:
    """The Testbed document describes /testbed/showcase."""
    document = export_openapi.build_testbed_document()

    assert "/testbed/showcase" in document["paths"]


def test_writing_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    """Two writes of the same document are byte-identical, so a drift check can compare them."""
    first_engine = tmp_path / "engine_first.json"
    second_engine = tmp_path / "engine_second.json"
    first_testbed = tmp_path / "testbed_first.json"
    second_testbed = tmp_path / "testbed_second.json"

    export_openapi.write_document(export_openapi.build_engine_document(), first_engine)
    export_openapi.write_document(export_openapi.build_engine_document(), second_engine)
    export_openapi.write_document(export_openapi.build_testbed_document(), first_testbed)
    export_openapi.write_document(export_openapi.build_testbed_document(), second_testbed)

    assert first_engine.read_bytes() == second_engine.read_bytes()
    assert first_testbed.read_bytes() == second_testbed.read_bytes()


def test_every_logged_fact_of_the_payment_model_has_a_group_and_a_definition() -> None:
    """Only payee_risk, the account model's score, is not one of the logged features and so has neither."""
    from api.v1.console_explain import feature_meaning
    from decisions.payment_scorer import DEFAULT_FEATURE_ORDER_PATH, load_payment_feature_order

    names = load_payment_feature_order(DEFAULT_FEATURE_ORDER_PATH)["features"]
    without_meaning = [name for name in names if None in feature_meaning(name)]

    assert without_meaning == ["payee_risk"]
