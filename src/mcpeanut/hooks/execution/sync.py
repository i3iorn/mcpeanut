import threading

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
        return result["value"] if finished else None
