from .model.context import HookRequest, HookSpec
from .model.listener import ListenerSpec
from .registry.hooks import HookRegistry
from .registry.listeners import ListenerRegistry
from .core.engine import HookEngine

HOOKS = HookRegistry()
LISTENERS = ListenerRegistry()
ENGINE = HookEngine(HOOKS, LISTENERS)

def HOOK(request):
    return ENGINE.fire(request)

__all__ = [
    'HOOKS',
    'LISTENERS',
    'ENGINE',
    "HookRequest",
    "HookSpec",
    "ListenerSpec"
]