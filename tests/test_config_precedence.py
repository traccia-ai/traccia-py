"""init() and start_tracing() resolve each option as explicit > environment > file > default (TRC-296).

False and 0 are real values at every level, aliases (enable_file / enable_file_exporter)
must not overwrite each other, environment toggles apply with or without a config file,
and unknown options are rejected. auto_start_trace precedence lives in test_auto_start.py.
"""

from __future__ import annotations

import pytest

import traccia
from traccia import auto, get_tracer_provider, set_tracer_provider
from traccia import config as sdk_config
from traccia.errors import ConfigError
from traccia.processors.cost_processor import CostAnnotatingProcessor
from traccia.processors.logging_processor import LoggingSpanProcessor
from traccia.processors.rate_limiter import RateLimitingSpanProcessor
from traccia.processors.redaction_processor import RedactionSpanProcessor
from traccia.processors.token_counter import TokenCountingProcessor
from traccia.tracer.provider import TracerProvider


class CollectingExporter:
    def __init__(self) -> None:
        self.spans = []

    def export(self, spans) -> bool:
        self.spans.extend(spans)
        return True

    def shutdown(self) -> None:
        pass


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """No TRACCIA_* variable, .env or config file from this machine; a fresh provider."""
    names = {name for names in sdk_config.ENV_VAR_MAPPING.values() for name in names}
    names |= {"TRACCIA_REDACT_PII", "TRACCIA_CONFIG_FILE", "AGENT_DASHBOARD_DEBUG", "AGENT_DASHBOARD_PROJECT_ID"}
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert sdk_config.find_config_file() is None

    traccia.stop_tracing()
    previous = get_tracer_provider()
    provider = TracerProvider()
    set_tracer_provider(provider)
    yield tmp_path
    traccia.stop_tracing()
    set_tracer_provider(previous)


def _toml(tmp_path, body: str) -> str:
    path = tmp_path / "traccia.toml"
    path.write_text(body, encoding="utf-8")
    return str(path)


def _init(**kwargs):
    """init() with the side effects these tests do not look at turned off."""
    kwargs.setdefault("exporter", CollectingExporter())
    kwargs.setdefault("enable_metrics", False)
    kwargs.setdefault("enable_patching", False)
    kwargs.setdefault("load_env", False)
    kwargs.setdefault("auto_start_trace", False)
    return traccia.init(**kwargs)


def _has(processor_type) -> bool:
    return any(isinstance(p, processor_type) for p in get_tracer_provider()._enrichment_processors)


def _sample_rate() -> float:
    return get_tracer_provider().get_sampler().sample_rate


# --- sample_rate -------------------------------------------------------------


def test_explicit_sample_rate_wins_over_environment(clean_env, monkeypatch):
    """Ticket repro: explicit 0.1 became the environment's 0.9."""
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "0.9")
    _init(sample_rate=0.1)
    assert _sample_rate() == 0.1


def test_explicit_sample_rate_zero_wins_over_environment(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "0.9")
    _init(sample_rate=0.0)
    assert _sample_rate() == 0.0


def test_start_tracing_explicit_sample_rate_wins_over_environment(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "0.9")
    auto.start_tracing(
        exporter=CollectingExporter(), sample_rate=0.1, enable_metrics=False, enable_patching=False, load_env=False
    )
    assert _sample_rate() == 0.1


def test_environment_sample_rate_applies_when_not_passed(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "0.9")
    _init()
    assert _sample_rate() == 0.9


def test_environment_sample_rate_wins_over_file(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "0.9")
    _init(config_file=_toml(clean_env, "[tracing]\nsample_rate = 0.2\n"))
    assert _sample_rate() == 0.9


def test_file_sample_rate_zero_is_kept(clean_env):
    _init(config_file=_toml(clean_env, "[tracing]\nsample_rate = 0.0\n"))
    assert _sample_rate() == 0.0


# --- exporter aliases ----------------------------------------------------------


def test_explicit_enable_file_exporter_survives_config_file_default(clean_env):
    """Ticket repro: the file's enable_file default (false) overwrote the explicit alias."""
    trace_file = clean_env / "traces.jsonl"
    config = _toml(clean_env, "[tracing]\nsample_rate = 1.0\n")
    _init(config_file=config, enable_file_exporter=True, file_exporter_path=str(trace_file))
    traccia.get_tracer("t").start_span("span").end()
    auto.force_flush()
    assert trace_file.exists() and trace_file.read_text(encoding="utf-8").strip()


def test_explicit_enable_file_exporter_false_wins_over_file_true(clean_env):
    trace_file = clean_env / "traces.jsonl"
    config = _toml(clean_env, f"[exporters]\nenable_file = true\nfile_exporter_path = '{trace_file.as_posix()}'\n")
    _init(config_file=config, enable_file_exporter=False)
    traccia.get_tracer("t").start_span("span").end()
    auto.force_flush()
    assert not trace_file.exists() or not trace_file.read_text(encoding="utf-8").strip()


def test_file_enable_file_applies_when_not_passed(clean_env):
    trace_file = clean_env / "traces.jsonl"
    config = _toml(clean_env, f"[exporters]\nenable_file = true\nfile_exporter_path = '{trace_file.as_posix()}'\n")
    _init(config_file=config)
    traccia.get_tracer("t").start_span("span").end()
    auto.force_flush()
    assert trace_file.read_text(encoding="utf-8").strip()


# --- feature toggles from the environment ---------------------------------------

TOGGLES = [
    # (option, env var, env value, processor, present when env applies)
    ("enable_costs", "TRACCIA_ENABLE_COSTS", "false", CostAnnotatingProcessor, False),
    ("enable_token_counting", "TRACCIA_ENABLE_TOKEN_COUNTING", "false", TokenCountingProcessor, False),
    ("enable_span_logging", "TRACCIA_ENABLE_SPAN_LOGGING", "true", LoggingSpanProcessor, True),
    ("redact_pii", "TRACCIA_REDACT_PII", "true", RedactionSpanProcessor, True),
]
TOGGLE_IDS = [t[0] for t in TOGGLES]


@pytest.mark.parametrize("option,env,value,processor,present", TOGGLES, ids=TOGGLE_IDS)
def test_environment_toggle_applies_without_config_file(clean_env, monkeypatch, option, env, value, processor, present):
    """Ticket repro: cost-disable and redaction toggles were ignored in the no-file path."""
    monkeypatch.setenv(env, value)
    _init()
    assert _has(processor) is present


@pytest.mark.parametrize("option,env,value,processor,present", TOGGLES, ids=TOGGLE_IDS)
def test_environment_toggle_applies_with_config_file(clean_env, monkeypatch, option, env, value, processor, present):
    monkeypatch.setenv(env, value)
    _init(config_file=_toml(clean_env, "[tracing]\nsample_rate = 1.0\n"))
    assert _has(processor) is present


@pytest.mark.parametrize("option,env,value,processor,present", TOGGLES, ids=TOGGLE_IDS)
def test_explicit_toggle_wins_over_environment(clean_env, monkeypatch, option, env, value, processor, present):
    monkeypatch.setenv(env, value)
    _init(**{option: not present})
    assert _has(processor) is (not present)


def test_explicit_false_wins_over_file_true(clean_env):
    _init(config_file=_toml(clean_env, "[instrumentation]\nenable_costs = true\n"), enable_costs=False)
    assert not _has(CostAnnotatingProcessor)


def test_environment_wins_over_file(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_ENABLE_COSTS", "true")
    _init(config_file=_toml(clean_env, "[instrumentation]\nenable_costs = false\n"))
    assert _has(CostAnnotatingProcessor)


# --- rate limiter ---------------------------------------------------------------


def test_environment_rate_limit_applies_without_config_file(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_MAX_SPANS_PER_SECOND", "50")
    _init()
    assert isinstance(auto._active_processor, RateLimitingSpanProcessor)


def test_explicit_rate_limit_applies(clean_env):
    _init(max_spans_per_second=50)
    assert isinstance(auto._active_processor, RateLimitingSpanProcessor)


# --- unsupported options --------------------------------------------------------


def test_unknown_init_option_is_rejected(clean_env):
    with pytest.raises(TypeError):
        _init(sampel_rate=0.5)


def test_unknown_config_file_option_is_rejected(clean_env):
    with pytest.raises(ConfigError):
        _init(config_file=_toml(clean_env, "[tracing]\nsampel_rate = 0.5\n"))


# --- Review of PR #75 -----------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["1.5", "not-a-number"])
def test_explicit_sample_rate_wins_over_an_invalid_environment_value(clean_env, monkeypatch, bad):
    """The value that wins is the one validated: an overridden environment value never stops init()."""
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", bad)
    _init(sample_rate=0.25)
    assert _sample_rate() == 0.25


def test_start_tracing_explicit_sample_rate_wins_over_an_unparsable_environment_value(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_SAMPLE_RATE", "not-a-number")
    traccia.start_tracing(
        exporter=CollectingExporter(), sample_rate=0.25, enable_metrics=False, enable_patching=False, load_env=False
    )
    assert _sample_rate() == 0.25


def test_explicit_project_wins_over_environment_project_id(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_PROJECT_ID", "env-project")
    _init(project="arg-project")
    assert traccia.runtime_config.get_project_id() == "arg-project"


def test_explicit_project_id_wins_over_explicit_project(clean_env):
    _init(project="alias-project", project_id="id-project")
    assert traccia.runtime_config.get_project_id() == "id-project"


def test_explicit_debug_false_wins_over_legacy_environment(clean_env, monkeypatch):
    monkeypatch.setenv("AGENT_DASHBOARD_DEBUG", "true")
    _init(debug=False)
    assert traccia.runtime_config.get_debug() is False


def test_legacy_debug_environment_still_applies_when_not_passed(clean_env, monkeypatch):
    monkeypatch.setenv("AGENT_DASHBOARD_DEBUG", "true")
    _init()
    assert traccia.runtime_config.get_debug() is True


# The same table as BOOLEAN_STRINGS in traccia-node's config-booleans-and-rate-limit.test.ts, so
# both SDKs read one traccia.toml the same way.
BOOLEAN_STRINGS = [
    ('"true"', True), ('"false"', False),
    ('"1"', True), ('"0"', False),
    ('"yes"', True), ('"no"', False),
    ('"on"', True), ('"off"', False),
    ('"True"', True), ('"FALSE"', False),
    ("true", True), ("false", False),
]


@pytest.mark.parametrize("written,expected", BOOLEAN_STRINGS)
def test_toml_boolean_strings_read_like_the_node_sdk(clean_env, written, expected):
    path = _toml(clean_env, f"[exporters]\nenable_console = {written}\n")
    assert sdk_config.load_set_config(config_file=path)["enable_console"] is expected


# --- Second review of PR #75 ----------------------------------------------------------------------


def test_explicit_max_queue_size_wins_over_an_unparsable_environment_value(clean_env, monkeypatch):
    """init() hands start_tracing() the resolved settings; start_tracing() must not re-parse the env."""
    monkeypatch.setenv("TRACCIA_MAX_QUEUE_SIZE", "bogus")
    _init(max_queue_size=4096)


@pytest.mark.parametrize(
    "option,bad_toml",
    [("auto_start_trace", "auto_start_trace = 5\n"), ("auto_trace_name", "auto_trace_name = 5\n")],
)
def test_explicit_auto_trace_options_win_over_an_invalid_file_value(clean_env, option, bad_toml):
    """auto_start_trace / auto_trace_name are named parameters, so they count as explicit overrides."""
    path = _toml(clean_env, "[tracing]\n" + bad_toml)
    _init(config_file=path, **{option: False if option == "auto_start_trace" else "my-trace"})


# --- Follow-up checks on PR #75 -------------------------------------------------------------------

# The same table as ENV_BOOLEAN_STRINGS in traccia-node's config-booleans-and-rate-limit.test.ts:
# an environment boolean reads like the same string in traccia.toml.
ENV_BOOLEAN_STRINGS = [
    ("true", True), ("false", False),
    ("1", True), ("0", False),
    ("yes", True), ("no", False),
    ("on", True), ("off", False),
    ("y", True), ("n", False),
    ("t", True), ("f", False),
    ("TRUE", True), (" Off ", False),
]


@pytest.mark.parametrize("written,expected", ENV_BOOLEAN_STRINGS)
def test_environment_boolean_strings_read_like_the_config_file(clean_env, monkeypatch, written, expected):
    monkeypatch.setenv("TRACCIA_ENABLE_CONSOLE", written)
    monkeypatch.setenv("TRACCIA_DEBUG", written)
    values = sdk_config.load_set_config()
    assert values["enable_console"] is expected
    assert values["debug"] is expected


def test_legacy_project_environment_variable_sets_the_project(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_PROJECT", "legacy-project")
    _init()
    assert traccia.runtime_config.get_project_id() == "legacy-project"


def test_project_id_environment_variable_wins_over_the_legacy_one(clean_env, monkeypatch):
    monkeypatch.setenv("TRACCIA_PROJECT", "legacy-project")
    monkeypatch.setenv("TRACCIA_PROJECT_ID", "id-project")
    _init()
    assert traccia.runtime_config.get_project_id() == "id-project"
