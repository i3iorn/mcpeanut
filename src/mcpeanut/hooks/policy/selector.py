class ListenerSelector:
    def select(self, listeners, categories):
        if categories:
            listeners = [l for l in listeners if l.category in categories]
        return sorted(listeners, key=lambda l: -l.priority)
