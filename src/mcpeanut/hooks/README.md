# Hook Engine

A modular, capability‑aware, sandboxed hook system designed for high‑performance event dispatch, safe listener execution, and fine‑grained lifecycle control.
The engine supports synchronous and asynchronous listeners, routing, state‑diff propagation, throttling, cooldowns, TTL, memory, and execution auditing.

## Features

- Modular architecture — each responsibility lives in its own module
- SafeContext sandbox — listeners only see what they’re allowed to
- Listener capabilities — restrict access to state, payload, metadata
- Lifecycle control — once, per_session, persistent
- Throttling & cooldowns — prevent runaway listeners
- TTL & budget — hard limits on listener execution
- Shadow mode — run listeners without affecting output
- Routing — listeners can return structured results
- State diffs — listeners can propose state updates
- Memory — small persistent per‑listener memory
- Audit trail — per‑listener timing and error tracking
- Async support — asyncio or background loop fallback

## Folder Structure

```bash
hook_engine/
  model/ - HookContext, HookSpec, ListenerSpec, ListenerCapabilities
  registry/ - HookRegistry, ListenerRegistry
  core/ - HookEngine, RecursionGuard
  policy/ - ListenerSelector, ListenerPolicy
  sandbox/ - SafeContext, ListenerSandbox
  execution/ - Sync + Async listener executors
  lifecycle/ - ListenerLifecycle, ListenerMemoryMerger
  routing/ - ListenerRouter, StateDiffMerger
```
Each module is small, predictable, and testable.

## Usage
### Register hooks
```python
from hook_engine.api.public import HOOKS
from hook_engine.model.context import HookSpec

HOOKS.register_hook(HookSpec(
    name="on_event",
    location="system:event"
))
```
### Register listeners
```python
from hook_engine.api.public import LISTENERS
from hook_engine.model.listener import ListenerSpec

def my_listener(ctx):
return {"route": "log", "message": "Hello"}

LISTENERS.add_listener("on_event", ListenerSpec(
    name="logger",
    callable=my_listener,
))
```

### Fire a hook
````python
from hook_engine.api.public import HOOK
from hook_engine.model.context import HookRequest

result = HOOK(HookRequest(hook_name="on_event"))
````
### Output Format

A hook invocation returns:

    results: […]
    state_diff: {…}
    routes: { route_name: […] }
    audit: […]

## Design Goals

- Safety first — listeners run in a controlled sandbox
- Predictability — strict recursion guards and execution limits
- Observability — full audit trail for debugging
- Extensibility — easy to add new policies, lifecycles, or routing modes
- Performance — minimal overhead, async‑aware, thread‑safe
## License

APACHE 2.0