import json
import math

from traccia.governance.serialization import json_safe


def test_json_safe_round_trips_mixed_dict_keys():
    result = json_safe(
        {
            None: "none",
            math.pi: "pi",
            float("nan"): "nan",
            float("inf"): "infinity",
            float("-inf"): "negative infinity",
        }
    )

    encoded = json.dumps(result, allow_nan=False)

    assert json.loads(encoded) == {
        "null": "none",
        str(math.pi): "pi",
        "NaN": "nan",
        "Infinity": "infinity",
        "-Infinity": "negative infinity",
    }
