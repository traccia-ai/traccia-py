import json
import math

from traccia.governance.serialization import json_safe


def test_json_safe_normalizes_nonfinite_dict_keys():
    result = json_safe({float("nan"): "nan", float("inf"): "infinity"})

    assert all(key is None for key in result)
    assert json.dumps(result, allow_nan=False) == '{"null": "infinity"}'


def test_json_safe_keeps_finite_float_dict_keys():
    result = json_safe({math.pi: "pi"})

    assert result == {math.pi: "pi"}
    json.dumps(result, allow_nan=False)
