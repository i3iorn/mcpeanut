class HookRegistry:
    def __init__(self):
        self._hooks = {}

    def register_hook(self, hook):
        self._hooks[hook.name] = hook

    def get_hook(self, name):
        return self._hooks.get(name)
