class ListenerRegistry:
    def __init__(self):
        self._listeners = {}

    def add_listener(self, hook_name, listener):
        self._listeners.setdefault(hook_name, []).append(listener)

    def remove_listener(self, hook_name, listener_name):
        lst = self._listeners.get(hook_name)
        if lst:
            self._listeners[hook_name] = [l for l in lst if l.name != listener_name]

    def list_listeners(self, hook_name):
        return list(self._listeners.get(hook_name, []))
