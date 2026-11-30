"""calls.jsonl: one line per MCP tool call, as the asd-improve and asd-tune servers log it."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError


def logged(
    fn: Callable,
    path: Callable[[], Path],
    expected: tuple[type[Exception], ...] = (ValueError,),
    extra: Callable[[], dict] | None = None,
) -> Callable:
    """Wrap a tool so that every call leaves a line in the log, however it ends: t, seconds,
    tool, args, error, result, then extra()'s fields.
    - A ToolError is the tool's own refusal: error is true, and it is raised as it is.
    - An `expected` exception, a bad argument found deeper down, is logged the same way and
      raised as a ToolError with its text, so the agent reads why.
    - Any other exception is a bug or a broken file: error is true, unexpected is true, and
      result is its type and text. The agent gets only the SDK's "Error executing tool".
    path() and extra() are called when the call ends."""

    def inner(**kwargs):
        t0 = time.time()
        err, crash, out = False, False, ""
        try:
            out = fn(**kwargs)
        except ToolError as e:
            out, err = str(e), True
            raise
        except expected as e:
            out, err = str(e), True
            raise ToolError(str(e)) from e
        except Exception as e:
            out, err, crash = f"{type(e).__name__}: {e}", True, True
            raise
        finally:
            text = (
                out
                if isinstance(out, str)
                else " ".join(x if isinstance(x, str) else "[image]" for x in out)
            )
            row = {
                "t": t0,
                "seconds": round(time.time() - t0, 1),
                "tool": fn.__name__,
                "args": kwargs,
                "error": err,
                "result": text[:8000],
            }
            row |= extra() if extra else {}
            if crash:
                row["unexpected"] = True
            log = path()
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
        return out

    inner.__name__ = fn.__name__
    inner.__doc__ = fn.__doc__
    inner.__annotations__ = fn.__annotations__
    inner.__wrapped__ = fn
    return inner
