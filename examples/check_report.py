"""Compare numerical artifacts with tolerance; enforce exact counts and schema."""
import json
import math
import sys
from pathlib import Path


def compare(expected, actual, path="root"):
    if type(expected) is dict:
        assert type(actual) is dict and expected.keys() == actual.keys(), path
        for key in expected:
            compare(expected[key], actual[key], path + "." + key)
    elif type(expected) is list:
        assert type(actual) is list and len(expected) == len(actual), path
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{i}]")
    elif type(expected) is float:
        assert type(actual) in (float, int) and math.isclose(expected, actual, rel_tol=3e-8, abs_tol=3e-8), path
    else:
        assert type(expected) is type(actual) and expected == actual, path


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python examples/check_report.py reference.json reproduced.json")
    compare(json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
    print("Schema and counts match; numerical values agree within 3e-8 tolerance.")
