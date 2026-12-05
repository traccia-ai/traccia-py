"""The async govern wrapper uses the dedicated policy-check executor."""

import asyncio
import importlib
import threading
from unittest.mock import patch

govern_module = importlib.import_module("traccia.governance.govern")


def test_govern_async_status_check_runs_in_the_policy_executor():
    calls = []
    sentinel = object()

    def check(agent_id, *, policy_fail_mode):
        calls.append((agent_id, policy_fail_mode, threading.get_ident()))

    async def main():
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()

        @govern_module.govern(agent_id="agent-a", policy_fail_mode="open", name="run")
        async def run():
            return sentinel

        with patch.object(govern_module, "check_agent_status", check):
            with patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as run_in_executor:
                assert await run() is sentinel

        assert len(calls) == 1
        agent_id, mode, check_thread = calls[0]
        assert (agent_id, mode) == ("agent-a", "open")
        assert check_thread != loop_thread
        assert all(call.args[0] is not None for call in run_in_executor.call_args_list)

    asyncio.run(main())
