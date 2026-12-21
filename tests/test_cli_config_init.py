"""Tests for `traccia config init` writing the config template."""

from traccia import cli


def test_config_init_writes_template(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert cli.main(["config", "init"]) == 0

    config_text = (tmp_path / "traccia.toml").read_text()
    assert 'endpoint = "https://api.traccia.ai/v2/traces"' in config_text
    assert len(config_text) > 0
    captured = capsys.readouterr()
    assert "Failed to create config file" not in captured.err
