import time
from .safe_context import SafeContext

class ListenerSandbox:
    def call(self, fn, ctx, listener):
        if listener.budget <= 0:
            return None
        listener.budget -= 1

        safe_ctx = SafeContext(ctx, listener.capabilities)
        safe_ctx.metadata.setdefault("listener_memory", dict(listener.memory))

        try:
            return fn(safe_ctx)
        except Exception as e:
            listener.error_count += 1
            ctx.metadata.setdefault("exceptions", []).append({
                "listener": listener.name,
                "error": repr(e),
                "timestamp": time.time(),
            })
            return None
