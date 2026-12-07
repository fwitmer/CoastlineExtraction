import ast
from datetime import datetime
import os


def _load_validate_and_compare_dates():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "DeeringAutoDownloadCode.py")
    with open(path, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    func_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "validate_and_compare_dates"
    )
    module = ast.Module(body=[func_node], type_ignores=[])
    namespace = {"datetime": datetime}
    exec(compile(module, path, "exec"), namespace)
    return namespace["validate_and_compare_dates"]


validate_and_compare_dates = _load_validate_and_compare_dates()


def test_validate_and_compare_dates_valid():
    assert validate_and_compare_dates("2020-06-01", "2020-08-31") == (
        True,
        "2020-06-01",
        "2020-08-31",
    )


def test_validate_and_compare_dates_invalid_cases():
    assert validate_and_compare_dates("2008-06-01", "2020-08-31") == (
        False,
        "2008-06-01",
        "2020-08-31",
    )
    assert validate_and_compare_dates("2020-08-31", "2020-06-01") == (
        False,
        "2020-08-31",
        "2020-06-01",
    )
    assert validate_and_compare_dates("not-a-date", "2020-06-01") == (False, None, None)
