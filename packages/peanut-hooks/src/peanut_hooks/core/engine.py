import threading
import time
from dataclasses import replace
from .recursion import RecursionGuard
from ..policy.selector import ListenerSelector
from ..policy.rules import ListenerPolicy
from ..sandbox.runner import ListenerSandbox
from ..execution.sync import ListenerExecutorSync
from ..execution.async_ import ListenerExecutorAsync, schedule_async
from ..lifecycle.lifetime import ListenerLifecycle
from ..lifecycle.memory import ListenerMemoryMerger
from ..routing.router import ListenerRouter


class _Components:
    def __init__(self, selector, policy, sandbox, exec_sync, exec_async, lifecycle, memmerge, router):
        self.selector = selector
        self.policy = policy
        self.sandbox = sandbox
        self.exec_sync = exec_sync
        self.exec_async = exec_async
        self.lifecycle = lifecycle
        self.memmerge = memmerge
        self.router = router


class HookEngine:
    # Multi-threaded hook engine: uses threading.local() for
    # per-thread recursion guards and listener stacks. Concurrent
    # fires must not share depth/state — see _ensure_local().
    def __init__(self, hooks, listeners):
        self._hooks = hooks
        self._listeners = listeners

        # Genuinely thread-local. This used to be
        # `type("Local", (), {})()` — a plain object, so the
        # recursion depth counters and the listener stack were
        # shared by every thread. That matters because this engine
        # is itself multi-threaded (ListenerExecutorSync runs each
        # listener on its own thread, schedule_async starts
        # another): concurrent fires inflated each other's depth,
        # the unsynchronised `+= 1` / `-= 1` could drift
        # permanently and wedge the guard into always refusing, and
        # one thread's stack pop could remove another's entry.
        self._local = threading.local()

    def _ensure_local(self):
        """Initialise this thread's slice of the local state.

        threading.local() starts empty in each new thread rather
        than inheriting what the creating thread set, so every
        entry point into the engine has to establish its own.
        """

        if not hasattr(self._local, "hook_depth"):
            self._local.listener_stack = []
            self._local.hook_depth = {}
            self._local.global_depth = 0

        return self._local

    def fire(self, request):
        self._ensure_local()

        guard = RecursionGuard(self._local)
        if not guard.enter(request.hook_name):
            return self._empty_result()

        try:
            hook = self._hooks.get_hook(request.hook_name)

            # An unregistered hook name is a no-op, not a crash.
            # get_hook() returns None for an unknown name, and
            # _create_context() would then dereference it
            # (`hook.name`) and raise AttributeError — so a typo, or
            # a hook fired before its registration ran, took down
            # the caller.
            if hook is None:
                return self._empty_result()

            ctx = self._create_context(hook, request)
            self._prepare_context(ctx)

            components = self._create_components()
            listeners = self._select_listeners(request, components.selector)

            sync_results, state_diff, routes = self._execute_listeners(
                request,
                ctx,
                listeners,
                components
            )

            return {
                "results": sync_results,
                "state_diff": state_diff,
                "routes": routes,
                "audit": ctx.metadata["audit"],
            }

        finally:
            guard.exit(request.hook_name)

    def _create_components(self):
        return _Components(
            selector=ListenerSelector(),
            policy=ListenerPolicy(),
            sandbox=ListenerSandbox(),
            exec_sync=ListenerExecutorSync(ListenerSandbox()),
            exec_async=ListenerExecutorAsync(ListenerSandbox()),
            lifecycle=ListenerLifecycle(),
            memmerge=ListenerMemoryMerger(),
            router=ListenerRouter(),
        )

    def _empty_result(self):
        return {"results": [], "state_diff": {}, "routes": {}, "audit": []}

    def _create_context(self, hook, request):
        if hasattr(hook, "create_context"):
            ctx = hook.create_context(request)
            if ctx is not None:
                return ctx

        from ..model.context import HookContext
        return HookContext(
            hook_name=hook.name,
            location=hook.location,
            state=request.state,
            payload=request.payload,
            metadata=request.metadata,
        )

    def _prepare_context(self, ctx):
        ctx.metadata.setdefault("audit", [])
        ctx.metadata.setdefault("snapshot", {
            "state": dict(ctx.state),
            "payload": dict(ctx.payload),
        })

    def _select_listeners(self, request, selector):
        return selector.select(
            self._listeners.list_listeners(request.hook_name),
            request.categories,
        )

    def _execute_listeners(self, request, ctx, listeners, c):
        sync_results, state_diff, routes = [], {}, {}
        async_listeners = []
        now = time.time()

        for listener in listeners:
            # For sync execution, mutation is safe (serialized by
            # thread-local design). For async, use a copy to avoid
            # concurrent mutation of the registered spec.
            is_async = not listener.is_sync
            listener_exec = replace(listener) if is_async and listener.ttl is not None else listener

            if not c.policy.allow(listener_exec, ctx, now):
                continue

            if listener.ttl is not None:
                listener.ttl -= 1

            listener.last_run = now

            if listener.is_sync:
                self._local.listener_stack.append(listener.name)
                t0 = time.time()
                res = c.exec_sync.run(listener, ctx)
                t1 = time.time()

                ctx.metadata["audit"].append({
                    "listener": listener.name,
                    "start": t0,
                    "end": t1,
                    "duration": t1 - t0,
                })

                c.memmerge.merge(listener, res)
                c.router.route(listener, res, sync_results, state_diff, routes)

                self._local.listener_stack.pop()
                c.lifecycle.apply(
                    listener,
                    request.hook_name,
                    self._local.hook_depth.get(request.hook_name, 0),
                    self._listeners,
                )
            else:
                async_listeners.append(listener_exec)

        if async_listeners:
            schedule_async(async_listeners, ctx, c.exec_async)

        return sync_results, state_diff, routes
