import asyncio
import threading

class ListenerExecutorAsync:
    def __init__(self, sandbox):
        self.sandbox = sandbox

    async def run(self, listener, ctx):
        res = self.sandbox.call(listener.callable, ctx, listener)
        if asyncio.iscoroutine(res):
            await res

def schedule_async(listeners, ctx, executor):
    try:
        loop = asyncio.get_running_loop()
        for listener in listeners:
            loop.create_task(executor.run(listener, ctx))
    except RuntimeError:
        threading.Thread(
            target=_run_batch,
            args=(listeners, ctx, executor),
            daemon=True,
        ).start()

def _run_batch(listeners, ctx, executor):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    tasks = [executor.run(listener, ctx) for listener in listeners]
    loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
    loop.close()
