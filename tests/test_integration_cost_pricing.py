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

# One model name priced differently by two providers.
SHARED_MODEL = "shared-model"
PER_PROVIDER_OVERRIDE = {
    "openai/shared-model": {"prompt": 1.0, "completion": 2.0},
    "anthropic/shared-model": {"prompt": 10.0, "completion": 20.0},
}


class _Capture:
    def __init__(self):
        self.spans = []

    def export(self, spans):
        self.spans.extend(spans)
        return True

    def shutdown(self):
        pass


class _CostMetricCase(unittest.TestCase):
    pricing_override = OVERRIDE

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
            pricing_override=self.pricing_override,
        )
        self.addCleanup(stop_tracing)

    def recorded_costs(self):
        return [call.args[0] for call in self.recorder.record_cost.call_args_list]


class TestIntegrationCostMetricPricing(_CostMetricCase):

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


class TestLangChainCostMetricPerProvider(_CostMetricCase):
    pricing_override = PER_PROVIDER_OVERRIDE

    def run_llm(self, class_name):
        from langchain_core.outputs import LLMResult

        from traccia.integrations.langchain.callback import TracciaCallbackHandler

        handler = TracciaCallbackHandler()
        run_id = uuid.uuid4()
        handler.on_llm_start(
            {"id": ["langchain", "chat_models", class_name]},
            ["hello"],
            run_id=run_id,
            invocation_params={"model": SHARED_MODEL},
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
        return span

    def check_provider(self, class_name, vendor, cost):
        span = self.run_llm(class_name)
        self.assertEqual(span.attributes["llm.vendor"], vendor)
        self.assertEqual(span.attributes["llm.cost.usd"], cost)
        self.assertEqual(self.recorded_costs(), [cost])

    def test_cost_metric_uses_the_openai_price(self):
        self.check_provider("ChatOpenAI", "openai", 3.0)

    def test_cost_metric_uses_the_anthropic_price(self):
        self.check_provider("ChatAnthropic", "anthropic", 30.0)


if __name__ == "__main__":
    unittest.main()
