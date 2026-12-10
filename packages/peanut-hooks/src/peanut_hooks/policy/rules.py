class ListenerPolicy:
    def allow(self, listener, ctx, now):
        # ttl None means "no invocation limit"; `lifetime` is what
        # retires a listener. A finite ttl is opt-in.
        if listener.ttl is not None and listener.ttl <= 0:
            return False
        if listener.error_count >= listener.max_errors:
            return False
        if listener.cooldown_seconds > 0 and now - listener.last_run < listener.cooldown_seconds:
            return False
        if listener.execution_frequency > 0 and self._throttled(listener, now):
            return False
        if listener.condition:
            try:
                if not listener.condition(ctx):
                    return False
            except Exception as exc:
                listener.error_count += 1
                import logging
                logging.getLogger(__name__).warning(
                    "Listener condition failed: %s", exc
                )
                return False
        return True

    def _throttled(self, listener, now):
        window = listener.memory.setdefault("throttle_window", [])
        window[:] = [t for t in window if now - t < 1.0]
        if len(window) >= listener.execution_frequency:
            return True
        window.append(now)
        return False
