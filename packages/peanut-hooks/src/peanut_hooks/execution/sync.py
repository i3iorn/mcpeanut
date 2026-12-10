import threading
import time

from peanut_logging import get_logger

_logger = get_logger("hooks.execution")


class ListenerExecutorSync:
    def __init__(self, sandbox):
        self.sandbox = sandbox

    def run(self, listener, ctx):
        result = {}
        done = threading.Event()

        def target():
            result["value"] = self.sandbox.call(listener.callable, ctx, listener)
            done.set()

        t = threading.Thread(target=target, daemon=True)
        t.start()
        finished = done.wait(timeout=listener.timeout_seconds)

        if not finished:
            # A timed-out listener used to be discarded in silence:
            # nothing logged, error_count untouched, and an audit
            # entry that looked like a clean run. Record it the same
            # way ListenerSandbox.call() records an exception, so
            # the failure is actually discoverable.
            message = (
                f"Listener timed out after {listener.timeout_seconds}s."
            )

            listener.error_count += 1

            ctx.metadata.setdefault("exceptions", []).append(
                {
                    "listener": listener.name,
                    "error": message,
                    "timestamp": time.time(),
                }
            )

            _logger.warning(
                "Hook listener timed out.",
                extra={
                    "event": "hook_listener_timeout",
                    "listener": listener.name,
                    "hook_name": ctx.hook_name,
                    "timeout_seconds": listener.timeout_seconds,
                },
            )

            return None

        return result["value"]
