class Plateau:

    def __init__(self, window, tol=.005, min_steps=0, max_steps=None):
        self.window, self.tol, self.min_steps, self.max_steps = window, tol, min_steps, max_steps
        self.steps, self._sum, self.means = 0, 0., []

    def update(self, value):
        self.steps += 1
        self._sum += float(value)
        if self.steps % self.window == 0:
            self.means.append(self._sum / self.window)
            self._sum = 0.
            if self.steps >= self.min_steps and self.converged():
                return True
        return self.max_steps is not None and self.steps >= self.max_steps

    def converged(self):
        m = self.means
        if len(m) < 3:
            return False
        total, last = m[0] - m[-1], m[-2] - m[-1]
        return total <= 0 or last < self.tol * total

    def summary(self):
        return dict(converged=bool(self.converged()), steps=self.steps, window=self.window, tol=self.tol,
                    min_steps=self.min_steps, max_steps=self.max_steps, window_means=[float(x) for x in self.means])


def prefer_blocking_sync():
    try:
        import ctypes
        ctypes.CDLL('libcudart.so.12').cudaSetDeviceFlags(4)
    except OSError:
        pass
