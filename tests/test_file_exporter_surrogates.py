"""A lone surrogate in one span must not cost the file exporter the whole batch."""

import json

from traccia.exporter.file_exporter import FileExporter
from traccia.tracer.provider import TracerProvider


def test_lone_surrogate_is_replaced_and_the_batch_is_written(tmp_path):
    tracer = TracerProvider().get_tracer("test")
    healthy = tracer.start_span("healthy")
    healthy.end()
    broken = tracer.start_span("broken")
    broken.set_attribute("llm.completion", "half \ud83d")  # cut inside an emoji
    broken.set_attribute("pair", "\ud83d\ude00")
    broken.end()
    path = tmp_path / "traces.jsonl"

    assert FileExporter(str(path)).export([healthy, broken])

    spans = json.loads(path.read_text(encoding="utf-8"))["scopeSpans"][0]["spans"]
    assert [span["name"] for span in spans] == ["healthy", "broken"]
    assert spans[1]["attributes"]["llm.completion"] == "half \ufffd"
    assert spans[1]["attributes"]["pair"] == "\U0001f600"
