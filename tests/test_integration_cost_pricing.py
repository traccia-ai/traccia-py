"""LangChain and CrewAI cost metrics use the same prices as span costs (issue #89)."""

import os
import tempfile
import unittest
import unittest.mock
import uuid
from types import SimpleNamespace

from traccia import cost_resolver, stop_tracing
from traccia.auto import start_tracing

MODEL = "my-finetuned-model"
# Per 1K tokens: 1000 prompt + 1000 completion tokens cost 3.0.
OVERRIDE = {MODEL: {"prompt": 1.0, "completion": 2.0}}


class _Capture:
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return True

    def shutdown(self):
        pass


class TestIntegrationCostMetricPricing(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("TRACCIA_", "AGENT_DASHBOARD_"))}
        environ = unittest.mock.patch.dict(os.environ, dict(env, HOME=directory.name), clear=True)
        environ.start()
        self.addCleanup(environ.stop)

        # start_tracing() replaces the process-wide resolver; put it back afterwards.
        resolver = unittest.mock.patch.object(cost_resolver, "_resolver", None)
        resolver.start()
        self.addCleanup(resolver.stop)

        self.recorder = unittest.mock.MagicMock()
        recorder = unittest.mock.patch(
            "traccia.metrics.recorder.get_metrics_recorder", return_value=self.recorder
        )
        recorder.start()
        self.addCleanup(recorder.stop)

        self.capture = _Capture()
        start_tracing(
            exporter=self.capture,
            enable_patching=False,
            enable_metrics=False,
            load_env=False,
            pricing_override=OVERRIDE,
        )
        self.addCleanup(stop_tracing)

    def recorded_costs(self):
        return [call.args[0] for call in self.recorder.record_cost.call_args_list]

    def test_langchain_cost_metric_uses_pricing_override(self):
        from langchain_core.outputs import LLMResult

        from traccia.integrations.langchain.callback import TracciaCallbackHandler

        handler = TracciaCallbackHandler()
        run_id = uuid.uuid4()
        handler.on_llm_start(
            {"id": ["langchain", "llms", "FakeLLM"]},
            ["hello"],
            run_id=run_id,
            invocation_params={"model": MODEL},
        )
        handler.on_llm_end(
            LLMResult(
                generations=[[]],
                llm_output={"token_usage": {"prompt_tokens": 1000, "completion_tokens": 1000}},
            ),
            run_id=run_id,
        )
        stop_tracing()

        [span] = self.capture.spans
        self.assertEqual(span.attributes["llm.cost.usd"], 3.0)
        self.assertEqual(self.recorded_costs(), [3.0])

    def test_crewai_cost_metric_uses_pricing_override(self):
        from traccia.integrations.crewai.instrumentation import _create_llm_wrapper

        call = _create_llm_wrapper(lambda llm, messages, callbacks=None: "done", "crewai.llm.call")
        usage = SimpleNamespace(total_tokens=2000, prompt_tokens=1000, completion_tokens=1000)
        call(
            SimpleNamespace(model=MODEL),
            [{"role": "user", "content": "hello"}],
            callbacks=[SimpleNamespace(token_cost_process=usage)],
        )

        self.assertEqual(self.recorded_costs(), [3.0])


if __name__ == "__main__":
    unittest.main()
