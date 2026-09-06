from contextvars import ContextVar
import threading


class StoreProxy:
    def __init__(self, state):
        object.__setattr__(self, "state", state)

    def __getattr__(self, name):
        return getattr(self.state.current(), name)

    def __setattr__(self, name, value):
        setattr(self.state.current(), name, value)


class ApplicationState:
    def __init__(self, store):
        self.active = store
        self.generation = 0
        self.activation_lock = threading.Lock()
        self.context = ContextVar(f"fencingly_store_{id(self)}", default=None)
        self.proxy = StoreProxy(self)

    def current(self):
        selected = self.context.get()
        return self.active if selected is None else selected

    def bind(self):
        return self.context.set(self.active)

    def reset(self, token):
        self.context.reset(token)

    def activate(self, store):
        self.active = store
        self.generation += 1


class WorkspaceContextMiddleware:
    def __init__(self, app, state):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        token = self.state.bind()
        try:
            await self.app(scope, receive, send)
        finally:
            self.state.reset(token)
