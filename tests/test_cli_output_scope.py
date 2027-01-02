"""Parse errors on non-eval CLI commands must not overwrite --output files."""

from __future__ import annotations

import json

import pytest

from traccia.cli import _argv_output, main


@pytest.mark.parametrize(
    "argv_prefix",
    [
        pytest.param(["doctor"], id="doctor"),
        pytest.param(["check"], id="check"),
        pytest.param(["pricing", "status"], id="pricing_status"),
        pytest.param(["config", "init"], id="config_init"),
        pytest.param(
            ["--config", "eval", "doctor"], id="config_named_eval_then_doctor"
        ),
        pytest.param(["--config=eval", "check"], id="config_equals_eval_then_check"),
    ],
)
def test_non_eval_parse_error_does_not_overwrite_output_file(tmp_path, argv_prefix):
    target = tmp_path / "keep.json"
    target.write_text('{"keep": true}', encoding="utf-8")

    code = main([*argv_prefix, "--output", str(target)])

    assert code == 2
    assert target.read_text(encoding="utf-8") == '{"keep": true}'
    assert _argv_output([*argv_prefix, "--output", str(target)]) is None


def test_root_output_flag_before_eval_is_ignored(tmp_path):
    target = tmp_path / "keep.json"
    target.write_text('{"keep": true}', encoding="utf-8")

    code = main(["--output", str(target), "eval", "task.py"])

    assert code == 2
    assert target.read_text(encoding="utf-8") == '{"keep": true}'
    assert _argv_output(["--output", str(target), "eval", "task.py"]) is None


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param(["eval"], id="eval"),
        pytest.param(["--config", "traccia.toml", "eval"], id="global_config_space"),
        pytest.param(["--config=traccia.toml", "eval"], id="global_config_equals"),
        pytest.param(["--config", "eval", "eval"], id="config_named_eval_then_eval"),
    ],
)
def test_eval_parse_error_still_writes_summary(tmp_path, prefix):
    out = tmp_path / "summary.json"

    code = main(
        [*prefix, "task.py", "--output", str(out), "--dataset", "demo", "--nope"]
    )

    assert code == 2
    body = json.loads(out.read_text(encoding="utf-8"))
    assert body["exit_code"] == 2
    assert body["code"] == "bad_flags"
