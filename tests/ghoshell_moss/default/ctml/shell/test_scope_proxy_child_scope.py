import asyncio
import time

import pytest

from ghoshell_moss.core import PyChannel, new_ctml_shell
from ghoshell_moss.core.duplex.thread_channel import create_thread_bridge


@pytest.mark.asyncio
async def test_all_scope_with_proxied_child_scope_finishes():
    """<all> 套一个 **远端 (proxy) 子 channel** 的 scope 时必须能收口.

    D21 17:13 的真实现场与本地子 channel 的区别就在这里: `matrix.mesh.webview_screen`
    是 duplex 代理, scope 的 enter/exit 要跨桥走一趟.

    D24 15:10 修: 原来用 `wait_tasks(timeout=5.0)` 断言 `not pending` —— 但
    `clear_undone` 默认 True, 超时未完成的任务会在 finally 里被标记成 done, 所以这条断言
    永远成立, 测试只是空等了 5 秒. 真正的收口证据是**不用兜底清理也全部完成**.
    """
    provider_main = PyChannel(name="provider")
    child = PyChannel(name="child")

    @child.build.command()
    async def quick() -> int:
        return 1

    provider_main.import_channels(child)

    provider, proxy = create_thread_bridge("proxy")
    shell = new_ctml_shell("scope-all-proxy")
    shell.main_channel.import_channels(proxy)

    async with provider.arun(provider_main):
        async with shell:
            await shell.wait_connected("proxy")
            async with shell.interpreter_in_ctx(clear_after_exit=True) as interpreter:
                started = time.monotonic()
                interpreter.feed("<all><proxy.child:_><proxy.child:quick/></proxy.child:_></all>\n")
                # clear_undone=False: 不开兜底清理, 未收口的任务会如实留在 pending 里.
                tasks = await interpreter.wait_tasks(timeout=5.0, throw=False, clear_undone=False)
                waited = time.monotonic() - started
                pending = [t.caller_name() for t in tasks.values() if not t.done()]
                assert not pending, f"scope never closed, still pending: {pending} (waited {waited:.2f}s)"


@pytest.mark.asyncio
async def test_scope_timeout_runs_from_the_moment_the_scope_opens():
    """scope 的 timeout 是硬期限: 从 scope 开出时起算, 不等 enter 执行.

    现场: 同一条 channel 上还有阻塞命令没跑完, scope 的 enter 还在队列里排队; 换成
    duplex proxy, provider 的事件循环被堵住时, 连 enter 的完成信号都回不来. 如果计时
    从"enter 执行"才开始, 这条 scope 就永远等不到自己的期限.
    """
    shell = new_ctml_shell("scope-timeout-from-open")
    channel = PyChannel(name="slowpoke")
    occupied: list[int] = []
    ran: list[int] = []

    @channel.build.command()
    async def occupy() -> int:
        await asyncio.sleep(0.5)
        occupied.append(1)
        return 1

    @channel.build.command()
    async def quick() -> int:
        ran.append(1)
        return 1

    shell.main_channel.import_channels(channel)

    async with shell:
        async with shell.interpreter_in_ctx(clear_after_exit=True) as interpreter:
            # occupy 先占住 slowpoke 的队列; 带 timeout 的 scope 在它后面排队.
            interpreter.feed('<slowpoke:occupy/><slowpoke:_ timeout="0.1"><slowpoke:quick/></slowpoke:_>\n')
            await interpreter.wait_tasks(timeout=2.0, throw=False, clear_undone=False)

    assert occupied == [1], "occupy must have run to completion — it is the blocking head"
    assert ran == [], "the scope's timeout must have closed it before its own command could run"
