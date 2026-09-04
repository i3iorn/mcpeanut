class ListenerRouter:
    def route(self, listener, res, sync_results, state_diff, routes):
        if listener.shadow:
            return
        if isinstance(res, dict) and "route" in res:
            routes.setdefault(res["route"], []).append(res)
        elif isinstance(res, dict) and "state" in res:
            state_diff.update(res["state"])
        elif res is not None:
            sync_results.append(res)
