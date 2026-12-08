__all__ = ["Conduit"]


def __getattr__(name: str):
    # Loaded on first use so importing `rebayes.core.algebras` does not pull in
    # the training stack, which imports `rebayes.formal` and would close a cycle.
    if name == "Conduit":
        from .conduit import Conduit

        return Conduit
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
