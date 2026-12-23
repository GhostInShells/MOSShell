"""ModuleEval — SIGINT must abort user code, never a foreign greenlet.

Regression for the Playwright timeout incident: the eval server aborts a
timed-out request by sending itself SIGINT. When the running code was a
Playwright sync call, the interrupt landed inside Playwright's dispatcher
greenlet, killed it, and left every later call spinning on a dead greenlet
(page.screenshot hanging forever, the serial eval loop blocked behind it).

The eval server now raises KeyboardInterrupt only when the current greenlet
is the main one; inside a foreign greenlet the interrupt is dropped.
"""

import asyncio

import pytest

from ghoshell_moss.tools.module_eval import ModuleEval

GREENLET_DOMAIN = """
import time
import greenlet

calls = 0


def _dispatcher():
    \"\"\"A foreign greenlet that blocks on every switch — a stand-in for
    Playwright's sync-API dispatcher. It only dies if something raises inside.\"\"\"
    global calls
    while True:
        time.sleep(0.6)
        calls += 1
        greenlet.getcurrent().parent.switch("done")


dispatcher = greenlet.greenlet(_dispatcher)
dispatcher.switch()          # boot: calls == 1


def foreign_call():
    \"\"\"Enter the foreign greenlet the way Playwright's sync API does.\"\"\"
    return dispatcher.switch()


def dispatcher_alive():
    return not dispatcher.dead


def call_count():
    return calls
"""


@pytest.fixture
def greenlet_domain(tmp_path):
    pytest.importorskip("greenlet")
    p = tmp_path / "greenlet_domain.py"
    p.write_text(GREENLET_DOMAIN)
    return str(p)


class TestModuleEvalInterrupt:
    @pytest.mark.asyncio
    async def test_timeout_still_frees_plain_python(self, tmp_path):
        """After a timeout the evaluation runtime still runs the next call."""
        domain = tmp_path / "plain.py"
        domain.write_text("x = 1\n")
        async with ModuleEval(str(domain)) as ev:
            with pytest.raises(asyncio.TimeoutError):
                await ev.exec("import time; time.sleep(60)", timeout=0.2)
            assert "2" in await ev.exec("print(x + 1)", timeout=5.0)

    @pytest.mark.asyncio
    async def test_interrupt_aborts_plain_python(self, tmp_path):
        """interrupt() still aborts an ordinary blocking call."""
        domain = tmp_path / "plain.py"
        domain.write_text("x = 1\n")
        async with ModuleEval(str(domain)) as ev:
            task = asyncio.create_task(ev.exec("import time; time.sleep(30)", timeout=30.0))
            await asyncio.sleep(0.2)
            ev.interrupt()
            result = await asyncio.wait_for(task, timeout=5.0)
            assert "KeyboardInterrupt" in result
            assert "2" in await ev.exec("print(x + 1)", timeout=5.0)

    @pytest.mark.asyncio
    async def test_timeout_does_not_kill_a_foreign_greenlet(self, greenlet_domain):
        """A timeout SIGINT landing in a foreign greenlet must leave it alive."""
        async with ModuleEval(greenlet_domain) as ev:
            with pytest.raises(asyncio.TimeoutError):
                await ev.exec("print(foreign_call())", timeout=0.15)
            # The timed-out call finishes on its own; the loop is healthy after.
            assert "True" in await ev.exec("print(dispatcher_alive())", timeout=5.0)
            # The foreign greenlet still runs its calls (calls: 1 boot + 1 timed-out
            # + 1 now), and the next call returns normally.
            assert "done 3" in await ev.exec(
                "print(foreign_call(), call_count())", timeout=5.0
            )
