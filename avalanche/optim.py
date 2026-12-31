import numpy as np


class Optimizer:
    def __init__(self, params):
        self.params = list(params)

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()

    def step(self):
        raise NotImplementedError("Subclasses of Optimizer must implement step().")


class SGD(Optimizer):
    def __init__(self, params, lr=1e-2, momentum=0.0, weight_decay=0.0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._vel = [None] * len(self.params)
        # Reuse one scratch array per param to avoid allocating every step.
        self._buf = [np.empty_like(p.data) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            dtype = p.dtype.type
            buf = self._buf[i]

            if self.weight_decay != 0.0:
                np.multiply(p.data, dtype(self.weight_decay), out=buf)
                np.add(buf, p.grad, out=buf)
                g = buf
            else:
                g = p.grad

            if self.momentum != 0.0:
                v = self._vel[i]
                if v is None:
                    v = g.copy()
                    self._vel[i] = v
                else:
                    v *= dtype(self.momentum)
                    v += g
                g = v

            np.multiply(g, dtype(self.lr), out=buf)
            p.data -= buf


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        beta1, beta2 = betas
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError(f"Invalid beta1 parameter: {beta1}")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError(f"Invalid beta2 parameter: {beta2}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        super().__init__(params)
        self.lr = lr
        self.betas = (beta1, beta2)
        self.eps = eps
        self.weight_decay = weight_decay
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]
        # Two scratch arrays let us do all Adam math in-place with zero temp allocs.
        self._buf1 = [np.empty_like(p.data) for p in self.params]
        self._buf2 = [np.empty_like(p.data) for p in self.params]
        self._steps = [0] * len(self.params)

    def step(self):
        beta1, beta2 = self.betas
        use_wd = self.weight_decay != 0.0
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            self._steps[i] += 1
            t = self._steps[i]

            dtype = p.dtype.type
            b1 = dtype(beta1)
            b1_rest = dtype(1.0 - beta1)
            b2 = dtype(beta2)
            b2_rest = dtype(1.0 - beta2)
            eps = dtype(self.eps)
            # Fold bias-correction terms into two scalars.
            step_size = dtype(self.lr / (1.0 - beta1**t))
            inv_sqrt_bc2 = dtype(1.0 / np.sqrt(1.0 - beta2**t))

            m = self._m[i]
            v = self._v[i]
            buf1 = self._buf1[i]
            buf2 = self._buf2[i]

            if use_wd:
                np.multiply(p.data, dtype(self.weight_decay), out=buf1)
                np.add(buf1, p.grad, out=buf1)
                g = buf1
            else:
                g = p.grad

            m *= b1
            np.multiply(g, b1_rest, out=buf2)
            m += buf2

            v *= b2
            np.multiply(g, g, out=buf2)
            buf2 *= b2_rest
            v += buf2

            np.sqrt(v, out=buf1)
            buf1 *= inv_sqrt_bc2
            buf1 += eps
            np.divide(m, buf1, out=buf2)
            buf2 *= step_size
            p.data -= buf2
