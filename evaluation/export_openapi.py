# File: evaluation/export_openapi.py
# Purpose: Writes the two OpenAPI documents the console's TypeScript types are generated from.
#
# WHAT: Builds the console-enabled engine app exactly as tests/integration/test_console_endpoints.py does (the same
# FastAPI class, ORJSONResponse and include_console_routes), reads the Testbed app's document, and writes both to
# ui/openapi/ with sorted keys. Sorted keys and a fixed indent make the files byte-identical on every run, so a
# drift check can compare them.
#
# WHY: The frontend's types must come from the real response models, not from a hand-written copy. If an endpoint's
# shape changes, regenerating these files shows the difference.
#
# WHY HERE: this file imports the Testbed API, which is evaluation-side code. Only evaluation, showcase and tests may
# import evaluation code (config/truth_store.yaml allowed_reader_folders), so the exporter lives in evaluation/ rather
# than in scripts/.
#
# RUN: py -3.12 -m evaluation.export_openapi   (from the repository root)
#
# ERRORS: A missing import or an app that cannot describe its routes raises and the script exits non-zero; it never
# writes a partial document.

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import ORJSONResponse

from api.main import include_console_routes
from evaluation.testbed_api.app import app as testbed_app

#: The repository root, one level above this file's folder.
REPO_ROOT = Path(__file__).resolve().parents[1]

#: Where the generated documents live, next to the UI that consumes them.
UI_OPENAPI_DIR = REPO_ROOT / "ui" / "openapi"


def build_engine_document() -> dict[str, Any]:
    """Builds the OpenAPI document of the console-enabled engine API.

    WHY a fresh app: the shared api.main.app is not mounted when config.console_api_enabled is False, so the
    console routes would be missing. This uses the same include_console_routes() the console tests call.

    Returns:
        The document as a dictionary, with every /v1/console route included.
    """
    engine_app = FastAPI(title="PROJECT-ashFALL console", default_response_class=ORJSONResponse)
    include_console_routes(engine_app)
    return engine_app.openapi()


def build_testbed_document() -> dict[str, Any]:
    """Builds the OpenAPI document of the read-only Testbed API.

    Returns:
        The document of evaluation.testbed_api.app, including /testbed/showcase.
    """
    return testbed_app.openapi()


def write_document(document: dict[str, Any], path: Path) -> None:
    """Writes a document as stable JSON: sorted keys, two-space indent and one trailing newline.

    Args:
        document: The OpenAPI document.
        path: The file to write; its parent folder must exist.
    """
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    """Writes both documents into ui/openapi/."""
    UI_OPENAPI_DIR.mkdir(parents=True, exist_ok=True)
    write_document(build_engine_document(), UI_OPENAPI_DIR / "engine.json")
    write_document(build_testbed_document(), UI_OPENAPI_DIR / "testbed.json")


if __name__ == "__main__":
    main()
