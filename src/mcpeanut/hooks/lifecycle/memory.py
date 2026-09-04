class ListenerMemoryMerger:
    def merge(self, listener, res):
        if isinstance(res, dict) and "memory" in res:
            listener.memory.update(res["memory"])
