class ListenerLifecycle:
    def apply(self, listener, hook_name, depth, registry):
        if listener.lifetime.value == "once":
            registry.remove_listener(hook_name, listener.name)
        elif listener.lifetime.value == "per_session" and depth == 0:
            registry.remove_listener(hook_name, listener.name)
