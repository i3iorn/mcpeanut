class CanBeLogged:
    def to_log(self) -> tuple[str, dict[str, dict]]:
        return self.__class__.__name__, {"extra": { self.__class__.__name__.lower(): {
            str(attr): str(self.__getattribute__(attr))
            for attr
            in self.__dir__()
            if not attr.startswith("_")
               and not callable(self.__getattribute__(attr))
        }}}
