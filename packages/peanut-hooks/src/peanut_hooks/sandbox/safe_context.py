import json


class SafeContext:
    __slots__ = ("hook_name", "location", "state", "payload", "metadata", "timestamp")

    def __init__(self, ctx, caps):
        self.hook_name = ctx.hook_name
        self.location = ctx.location
        self.state = dict(ctx.state) if caps & caps.READ_STATE else {}
        self.payload = dict(ctx.payload) if caps & caps.READ_PAYLOAD else {}
        self.metadata = dict(ctx.metadata) if caps & caps.READ_METADATA else {}
        self.timestamp = ctx.timestamp

    def as_dict(self) -> dict:
        return {
            "hook_name": self.hook_name,
            "location": self.location,
            "state": self.state,
            "payload": self.payload,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }

    def as_json(self) -> str:
        return json.dumps(self.as_dict())
