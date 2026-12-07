"""One `cua-driver mcp` process, driven from ATLAS's synchronous executor loop.

The executor is sync (LangChain tools), the MCP client is async. Rather than
re-implementing the driver's protocol, this holds a real `ClientSession` on a
dedicated thread with its own event loop and bridges each call with
`run_coroutine_threadsafe`.

The process matters: the driver costs RAM and startup time, so it is started
lazily on the first desktop action and reused for every later action in the
session. `stop()` closes the session and the subprocess deterministically.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
from contextlib import AsyncExitStack
from typing import Any

START_TIMEOUT = 30.0
CALL_TIMEOUT = 120.0


def default_command() -> str:
    """The installed `cua-driver` binary, preferring the one in this venv."""
    exe = "cua-driver.exe" if os.name == "nt" else "cua-driver"
    try:
        import cua_driver

        bundled = os.path.join(os.path.dirname(cua_driver.__file__), "bin", exe)
        if os.path.isfile(bundled):
            return bundled
    except Exception:
        pass
    found = shutil.which("cua-driver")
    if found:
        return found
    raise RuntimeError(
        "cua-driver is not installed. Install it (no admin needed) with the "
        "official installer from https://cua.ai/docs/cua-driver/quickstart."
    )


def _flatten(tool: str, result: Any) -> dict:
    """One MCP result as text + structured data + screenshots."""
    texts: list[str] = []
    images: list[str] = []
    for item in getattr(result, "content", None) or []:
        kind = getattr(item, "type", "")
        if kind == "text":
            value = getattr(item, "text", "") or ""
            if value.strip():
                texts.append(value)
        elif kind == "image":
            data = getattr(item, "data", None)
            if data:
                images.append(data)
    structured = getattr(result, "structured_content", None)
    return {
        "tool": tool,
        "text": "\n".join(texts).strip(),
        "structured": structured if isinstance(structured, dict) else {},
        "images": images,
        "is_error": bool(getattr(result, "is_error", False)),
    }


class CuaClient:
    """Sync facade over a persistent Cua Driver MCP stdio session."""

    def __init__(
        self,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        start_timeout: float = START_TIMEOUT,
        call_timeout: float = CALL_TIMEOUT,
    ):
        self._command = command
        self._args = list(args or ["mcp"])
        self._env = dict(env) if env is not None else None
        self._start_timeout = start_timeout
        self._call_timeout = call_timeout
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: Any = None
        self._stack: AsyncExitStack | None = None
        self._tools: list[dict] | None = None

    @property
    def running(self) -> bool:
        return self._session is not None

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Spawn the driver and complete the MCP handshake. Idempotent."""
        with self._lock:
            if self._session is not None:
                return
            ready = threading.Event()
            failure: list[BaseException] = []
            loop = asyncio.new_event_loop()
            self._loop = loop
            self._thread = threading.Thread(
                target=self._thread_main,
                args=(loop, ready, failure),
                name="cua-driver",
                daemon=True,
            )
            self._thread.start()
            ready.wait(self._start_timeout)
            if self._session is None:
                detail = failure[0] if failure else "timed out"
                self._reset()
                raise RuntimeError(f"cua-driver did not start: {detail}")

    def _thread_main(self, loop, ready, failure) -> None:
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._connect())
        except BaseException as exc:  # surfaced by start()
            failure.append(exc)
        finally:
            ready.set()
        try:
            loop.run_forever()
        finally:
            try:
                loop.run_until_complete(self._disconnect())
            except Exception:
                pass
            loop.close()

    async def _connect(self) -> None:
        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(
                stdio_client(
                    StdioServerParameters(
                        command=self._command or default_command(),
                        args=self._args,
                        env=self._env if self._env is not None else dict(os.environ),
                    )
                )
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._session = session

    async def _disconnect(self) -> None:
        stack, self._stack = self._stack, None
        self._session = None
        if stack is not None:
            await stack.aclose()

    def stop(self) -> None:
        """Close the session and the driver process. Safe to call twice."""
        with self._lock:
            loop, thread = self._loop, self._thread
            if loop is None:
                return
            try:
                if self._stack is not None:
                    future = asyncio.run_coroutine_threadsafe(self._disconnect(), loop)
                    future.result(10)
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
            if thread is not None:
                thread.join(5)
            self._reset()

    def _reset(self) -> None:
        self._thread = None
        self._loop = None
        self._session = None
        self._stack = None

    def __enter__(self) -> "CuaClient":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # -- calls -------------------------------------------------------------

    def call(
        self, tool: str, args: dict | None = None, timeout: float | None = None
    ) -> dict:
        """Run one CUA tool and flatten the MCP result for the executor."""
        self.start()
        loop = self._loop
        if loop is None:
            raise RuntimeError("cua-driver is not running")
        future = asyncio.run_coroutine_threadsafe(
            self._call(tool, args or {}), loop
        )
        try:
            return future.result(timeout or self._call_timeout)
        except TimeoutError:
            future.cancel()
            raise RuntimeError(f"{tool} timed out after {timeout or self._call_timeout}s")
        except Exception:
            # A dead transport must not be reused: drop it so the next action
            # starts a fresh driver instead of failing forever.
            if self._session is None or loop.is_closed():
                self._reset()
            raise

    async def _call(self, tool: str, args: dict) -> dict:
        session = self._session
        if session is None:
            raise RuntimeError("cua-driver is not connected")
        return _flatten(tool, await session.call_tool(tool, args))

    def tools(self) -> list[dict]:
        """The driver's tool list (`name` + `description`), cached per process."""
        self.start()
        if self._tools is not None:
            return self._tools
        loop = self._loop
        if loop is None:
            raise RuntimeError("cua-driver is not running")
        result = asyncio.run_coroutine_threadsafe(self._list_tools(), loop).result(
            self._call_timeout
        )
        self._tools = result
        return result

    async def _list_tools(self) -> list[dict]:
        session = self._session
        if session is None:
            raise RuntimeError("cua-driver is not connected")
        listed = await session.list_tools()
        return [
            {"name": t.name, "description": t.description or ""}
            for t in listed.tools
        ]
