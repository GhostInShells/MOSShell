"""
DshClient — a facade over the unary Remote verbs of the dsh web surface (0.1.5-rc.2).

Aligned to dsh 0.1.5's wire protocol after its move from apiproxy to Typert Remote (dotted
names and flat payloads are gone):
- URL: ``POST /api/{namespace}/{method}`` (a slash, not a dot)
- envelope: ``{type:'client-request', rpcId, method:'{ns}/{method}', payload:{args:{...}}}``
- response: ``{type:'server-response', rpcId, result:{ok:true,value} | {ok:false,error}}``

The args key is the Remote method's parameter name: most methods call it ``request``,
``session/list`` calls it ``_request``, and a method taking nothing
(``session/modelCatalog``) gets ``{}``. One named method per verb, so the method string is
written exactly once.

Minimal dependencies: it composes base_url + logger + timeout and builds its own http client.
It holds no launcher and knows nothing about ws, subprocesses or the process lifecycle.

Only the session verbs (session.*) and agentPreset's two **read-only** verbs (``list`` /
``read``) are mounted: the first is the only session surface with a consumer after the 0.1.5
migration, the second is the precondition for "pick a composition before creating an agent" —
the interface asks for it, and so does the driver. Everything else (the host / settings /
credentials / llm / skill / goal / workspace management faces) still has no consumer and is
not exposed here (the workspace list comes from the launcher's ``workspace/follow`` stream,
see launcher.py).
"""

from __future__ import annotations

import logging
import time
from typing import Any, TypeVar

import httpx
from ghoshell_dsh.v0_2_0.types import presets, sessions
from ghoshell_dsh.v0_2_0.types.rpc import RpcError
from pydantic import BaseModel

__all__ = [
    "DshClient",
    "DshRpcException",
    "DshTransportException",
]

_ValueT = TypeVar("_ValueT", bound=BaseModel)


class DshRpcException(Exception):
    """A business-level failure of a dsh rpc: carries RpcError(code/message/details)."""

    def __init__(self, method: str, error: RpcError) -> None:
        self.method = method
        self.error = error
        super().__init__(f"dsh rpc {method} failed [{error['code']}]: {error['message']}")


class DshTransportException(Exception):
    """The call produced no business answer — transport, HTTP, or envelope failure.

    This is deliberately distinct from :class:`DshRpcException`: that one means the server
    answered "no"; this one means no answer arrived at all. It carries the method and rpcId
    so a caller can match the failure to the call that produced it; the original exception
    stays as ``__cause__``. An RPC never ends in silence — either a value comes back or the
    caller sees this exception.
    """

    def __init__(self, method: str, rpc_id: str, cause: BaseException) -> None:
        self.method = method
        self.rpc_id = rpc_id
        self.cause = cause
        super().__init__(
            f"dsh rpc {method} (rpcId={rpc_id}) produced no result: "
            f"{type(cause).__name__}: {cause}"
        )


class DshClient:
    """A typed facade over the unary Remote verbs: one method per dsh Remote verb, no business
    logic of its own."""

    def __init__(
            self,
            base_url: str,
            logger: logging.Logger,
            *,
            timeout: float = 10.0,
            transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = base_url
        self._logger = logger
        # A transport is an injection point, not a test hook: a deployment may supply its
        # own stack (proxy, instrumentation). None keeps the default httpx transport.
        self._http_client = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._rpc_counter = 0

    @property
    def base_url(self) -> str:
        """The origin every call is posted to."""
        return self._base_url

    def rebase(self, base_url: str) -> None:
        """Point this client at another origin.

        Used when the transport learns the real address only after the server is up:
        an OS-assigned port is the motivating case, since the configured port is 0 until
        the server prints where it actually listens.
        """
        self._base_url = base_url

    async def post(self, path: str, body: dict[str, Any], *, timeout: float | None = None) -> Any:
        """POST a raw JSON body to a plain route and return its JSON answer.

        Not every route is a Remote: the page bridge is four ordinary routes, because it carries a
        job to a browser tab rather than an RPC to the engine. So this sits deliberately outside the
        envelope path — same client, same origin, no `{type, rpcId, payload}` wrapper.
        """
        resp = await self._http_client.post(
            f"{self._base_url}{path}",
            json=body,
            timeout=timeout if timeout is not None else self._http_client.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    async def _invoke(self, method: str, args: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        """Envelope + POST + the ok/failure branches — the half call / remote share.

        Every call leaves a perceivable outcome: a value on success, a typed exception on
        failure. A transport failure is never returned as an empty "maybe" — it becomes
        :class:`DshTransportException` carrying method + rpcId, and a business failure is
        :class:`DshRpcException`. Both are logged here, at the layer that knows the call.
        """
        self._rpc_counter += 1
        rpc_id = f"rpc-{self._rpc_counter}"
        envelope = {
            "type": "client-request",
            "rpcId": rpc_id,
            "method": method,
            "payload": {"args": args},
        }
        started = time.monotonic()
        try:
            resp = await self._http_client.post(
                f"{self._base_url}/api/{method}",
                json=envelope,
                timeout=timeout if timeout is not None else self._http_client.timeout,
            )
            resp.raise_for_status()
            result = resp.json()["result"]
            if not result["ok"]:
                error = result.get("error")
                if error is None:
                    error = {"code": "internal", "message": "no error", "details": {}}
                raise DshRpcException(method, error)
            value = result.get("value") or {}
        except DshRpcException as exc:
            self._logger.warning(
                "dsh rpc %s (rpcId=%s) rejected in %.2fs: [%s] %s",
                method, rpc_id, time.monotonic() - started,
                exc.error["code"], exc.error["message"],
            )
            raise
        except Exception as exc:
            self._logger.exception(
                "dsh rpc %s (rpcId=%s) produced no result in %.2fs",
                method, rpc_id, time.monotonic() - started,
            )
            raise DshTransportException(method, rpc_id, exc) from exc
        self._logger.info(
            "dsh rpc %s (rpcId=%s) ok in %.2fs", method, rpc_id, time.monotonic() - started,
        )
        return value

    async def call(
        self,
        method: str,
        params: BaseModel | None,
        value_cls: type[_ValueT],
        *,
        args_key: str | None = "request",
    ) -> _ValueT:
        """The engine: serialise params → wrap them as args → POST the envelope → on ok,
        ``value_cls.model_validate``; otherwise raise.

        ``method`` is the Remote endpoint (namespace/method, slash-separated). ``args_key`` is
        the parameter's name, and None means a verb that takes no argument (args={}).
        """
        payload = params.model_dump(exclude_none=True, by_alias=True) if params is not None else {}
        args: dict[str, Any] = {} if args_key is None else {args_key: payload}
        return value_cls.model_validate(await self._invoke(method, args))

    async def rpc(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        """A bare RPC: POST a client-request envelope and return the result dict, unvalidated.

        For verbs with no value (e.g. ``$events/result``). ``payload`` becomes the envelope's
        payload verbatim. The result contract is the same as ``_invoke``'s: ``ok:false`` raises
        :class:`DshRpcException`, a transport failure raises :class:`DshTransportException`, and
        only success returns the result — an error envelope is never handed back as-is to a
        caller that might not check it.
        """
        self._rpc_counter += 1
        rpc_id = f"rpc-{self._rpc_counter}"
        envelope = {
            "type": "client-request",
            "rpcId": rpc_id,
            "method": method,
            "payload": payload,
        }
        started = time.monotonic()
        try:
            resp = await self._http_client.post(
                f"{self._base_url}/api/{method}",
                json=envelope,
            )
            resp.raise_for_status()
            result = resp.json()["result"]
            if result.get("ok") is False:
                error = result.get("error")
                if error is None:
                    error = {"code": "internal", "message": "no error", "details": {}}
                raise DshRpcException(method, error)
        except DshRpcException as exc:
            self._logger.warning(
                "dsh rpc %s (rpcId=%s) rejected in %.2fs: [%s] %s",
                method, rpc_id, time.monotonic() - started,
                exc.error["code"], exc.error["message"],
            )
            raise
        except Exception as exc:
            self._logger.exception(
                "dsh rpc %s (rpcId=%s) produced no result in %.2fs",
                method, rpc_id, time.monotonic() - started,
            )
            raise DshTransportException(method, rpc_id, exc) from exc
        self._logger.info(
            "dsh rpc %s (rpcId=%s) ok in %.2fs", method, rpc_id, time.monotonic() - started,
        )
        return result

    async def plugin_call(self, path: str, payload: dict | None = None) -> dict:
        """The plugin webServer face (not Remote): a bare POST to ``{base}{path}``, returning the
        response as a JSON dict.

        How it divides work with call(): call() goes through the Remote client-request envelope
        (POST /api/{ns}/{method}); the HTTP routes a plugin registers go here — a raw JSON body,
        no envelope, and a response that is a plugin-defined JSON object.
        """
        resp = await self._http_client.post(f"{self._base_url}{path}", json=payload or {})
        resp.raise_for_status()
        return resp.json()

    async def remote(
        self,
        method: str,
        request: dict[str, Any] | None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """The bare door to a unary Remote verb: the input is a verbatim request object and the
        result is not validated.

        It exists for verbs that have no model of their own yet — a plugin's new verb (such as
        ``ghoshell/anchor``) reaches here first, and once its shape settles we decide whether it
        deserves a pydantic model. Validation moves to the caller, which knows the shape it wants.

        ``timeout`` is **this call's** read timeout: for a blocking verb (waitState, a consumed
        inject) the caller supplies how long to wait, and a connection timeout may not stand in
        for it — otherwise the client gives up long before the wait is over.
        """
        # A verb that takes no parameter has an empty args object, not a null request.
        args: dict[str, Any] = {} if request is None else {"request": request}
        return await self._invoke(method, args, timeout)

    async def typert(
        self,
        method: str,
        request: dict[str, Any] | None = None,
        *,
        args_key: str = "_request",
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Unary typert route: the request rides under the key its descriptor declares.

        The key is per-route, not a grand convention: ``session/list`` takes ``_request``,
        ``session/rename`` takes ``request``. Sending the wrong one is answered with
        ``gateway/arguments-invalid`` ("missing X; unexpected Y"), so it is passed in explicitly.
        """
        return await self._invoke(method, {args_key: request or {}}, timeout)

    def set_cookies(self, cookies: dict[str, str]) -> None:
        """Inject the dsh web auth cookies into later /api calls (a requestRejection requirement)."""
        self._http_client.cookies.update(cookies)

    async def close(self) -> None:
        await self._http_client.aclose()

    # ---- session verbs ---- #

    async def session_create(self, params: sessions.SessionCreateParams) -> sessions.SessionCreateValue:
        return await self.call("session/create", params, sessions.SessionCreateValue)

    # ---- agentPreset verbs (read-only) ---- #

    async def agent_presets(self) -> presets.AgentPresetRoster:
        """``agentPresets/list`` — every preset declaration this deployment supplies (no args)."""
        return await self.call(
            "agentPresets/list", None, presets.AgentPresetRoster, args_key=None
        )

    async def agent_preset(self, name: str) -> presets.AgentPresetDocument:
        """``agentPresets/read`` — one preset's composition.

        This verb's **only argument is the preset id itself**, so it cannot go through
        ``call()`` (which nests a params model under one key). It sends the args verbatim:
        ``{"agentPreset": name}``.
        """
        return presets.AgentPresetDocument.model_validate(
            await self._invoke("agentPresets/read", {"agentPreset": name})
        )
