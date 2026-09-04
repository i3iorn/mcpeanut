class StateDiffMerger:
    def merge(self, listener, res, state_diff):
        if isinstance(res, dict) and "state" in res:
            state_diff.update(res["state"])
