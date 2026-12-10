MAX_HOOK_DEPTH = 8
MAX_GLOBAL_DEPTH = 32

class RecursionGuard:
    def __init__(self, local):
        self.local = local

    def enter(self, hook_name):
        depth = self.local.hook_depth.get(hook_name, 0)
        if depth >= MAX_HOOK_DEPTH or self.local.global_depth >= MAX_GLOBAL_DEPTH:
            return False
        self.local.global_depth += 1
        self.local.hook_depth[hook_name] = depth + 1
        return True

    def exit(self, hook_name):
        self.local.global_depth = max(0, self.local.global_depth - 1)
        depth = self.local.hook_depth.get(hook_name, 1) - 1
        if depth <= 0:
            self.local.hook_depth.pop(hook_name, None)
        else:
            self.local.hook_depth[hook_name] = depth
