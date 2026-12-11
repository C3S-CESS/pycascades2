class temperature_series:
    def __init__(self, f):
        self.f = f

    def update(self, f):
        self.f = f

    def __call__(self, t):
        return self.f(t)
