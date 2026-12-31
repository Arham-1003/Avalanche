import numpy as np

_grad_enabled = True


def _empty():
    pass


def is_grad_enabled():
    return _grad_enabled


class no_grad:
    def __enter__(self):
        global _grad_enabled
        self._old_state = _grad_enabled
        _grad_enabled = False

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _grad_enabled
        _grad_enabled = self._old_state


def _unbroadcast(grad, target_shape):
    if grad.shape == target_shape:
        return grad

    if target_shape == ():
        return np.asarray(grad.sum(), dtype=grad.dtype)

    # First undo extra leading dimensions added by broadcasting.
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)

    # Then sum any axis that was stretched from size 1.
    for i, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)

    return grad


def _accumulate_grad(tensor, grad):
    if not tensor.requires_grad:
        return

    reduced = _unbroadcast(np.asarray(grad), tensor.shape)
    if reduced.dtype != tensor.dtype:
        reduced = reduced.astype(tensor.dtype, copy=False)

    if tensor.grad is None:
        # Copy on first write so later += never mutates a shared view.
        tensor.grad = np.array(reduced, dtype=tensor.dtype, copy=True)
    else:
        tensor.grad += reduced


def _ensure_tensor(x, ref_dtype=None):
    if isinstance(x, Tensor):
        return x
    if isinstance(x, np.ndarray):
        return Tensor(x, requires_grad=False)
    if ref_dtype is not None and np.issubdtype(ref_dtype, np.floating):
        return Tensor(x, requires_grad=False, dtype=ref_dtype)
    return Tensor(x, requires_grad=False)


def _normalize_axes(axis, ndim):
    if axis is None:
        return None
    if isinstance(axis, int):
        raw = [axis]
    else:
        raw = list(axis)
    out = []
    for a in raw:
        out.append(a if a >= 0 else a + ndim)
    return tuple(sorted(out))


class Tensor:
    # Let reverse ops handle expressions like np.array(...) + tensor.
    __array_ufunc__ = None

    def __init__(self, data, requires_grad=False, dtype=None, _children=(), _op=""):
        if isinstance(data, Tensor):
            arr = data.data if dtype is None else data.data.astype(dtype, copy=False)
        elif isinstance(data, np.ndarray):
            arr = data if dtype is None else data.astype(dtype, copy=False)
            if requires_grad and dtype is None and not np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float32)
        else:
            target_dtype = np.float32 if dtype is None else dtype
            arr = np.asarray(data, dtype=target_dtype)

        if requires_grad and not np.issubdtype(arr.dtype, np.floating):
            raise TypeError(
                f"Only floating-point tensors can require gradients, got dtype={arr.dtype}."
            )

        self.data = arr
        self.grad = None
        self.requires_grad = bool(requires_grad)
        self._prev = _children if self.requires_grad else ()
        self._backward = _empty
        self._op = _op

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self):
        return self.transpose()

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data.copy()

    def detach(self):
        return Tensor(self.data, requires_grad=False)

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        grad_info = f", requires_grad={self.requires_grad}" if self.requires_grad else ""
        op_info = f", op='{self._op}'" if self._op else ""
        return f"Tensor({self.data!r}{grad_info}{op_info})"

    def __add__(self, other):
        rhs = _ensure_tensor(other, self.dtype)
        track = _grad_enabled and (self.requires_grad or rhs.requires_grad)
        out = Tensor(
            np.asarray(self.data + rhs.data),
            requires_grad=track,
            _children=(self, rhs),
            _op="+",
        )
        if track:
            def _backward():
                if self.requires_grad:
                    _accumulate_grad(self, out.grad)
                if rhs.requires_grad:
                    _accumulate_grad(rhs, out.grad)

            out._backward = _backward
        return out

    def __radd__(self, other):
        return _ensure_tensor(other, self.dtype).__add__(self)

    def __neg__(self):
        track = _grad_enabled and self.requires_grad
        out = Tensor(
            np.asarray(-self.data),
            requires_grad=track,
            _children=(self,),
            _op="neg",
        )
        if track:
            def _backward():
                _accumulate_grad(self, -out.grad)

            out._backward = _backward
        return out

    def __sub__(self, other):
        rhs = _ensure_tensor(other, self.dtype)
        track = _grad_enabled and (self.requires_grad or rhs.requires_grad)
        out = Tensor(
            np.asarray(self.data - rhs.data),
            requires_grad=track,
            _children=(self, rhs),
            _op="-",
        )
        if track:
            def _backward():
                if self.requires_grad:
                    _accumulate_grad(self, out.grad)
                if rhs.requires_grad:
                    _accumulate_grad(rhs, -out.grad)

            out._backward = _backward
        return out

    def __rsub__(self, other):
        return _ensure_tensor(other, self.dtype).__sub__(self)

    def __mul__(self, other):
        rhs = _ensure_tensor(other, self.dtype)
        track = _grad_enabled and (self.requires_grad or rhs.requires_grad)
        out = Tensor(
            np.asarray(self.data * rhs.data),
            requires_grad=track,
            _children=(self, rhs),
            _op="*",
        )
        if track:
            def _backward():
                if self.requires_grad:
                    _accumulate_grad(self, out.grad * rhs.data)
                if rhs.requires_grad:
                    _accumulate_grad(rhs, out.grad * self.data)

            out._backward = _backward
        return out

    def __rmul__(self, other):
        return _ensure_tensor(other, self.dtype).__mul__(self)

    def __truediv__(self, other):
        rhs = _ensure_tensor(other, self.dtype)
        track = _grad_enabled and (self.requires_grad or rhs.requires_grad)
        out = Tensor(
            np.asarray(self.data / rhs.data),
            requires_grad=track,
            _children=(self, rhs),
            _op="/",
        )
        if track:
            def _backward():
                if self.requires_grad:
                    _accumulate_grad(self, out.grad / rhs.data)
                if rhs.requires_grad:
                    _accumulate_grad(rhs, -out.grad * self.data / (rhs.data * rhs.data))

            out._backward = _backward
        return out

    def __rtruediv__(self, other):
        return _ensure_tensor(other, self.dtype).__truediv__(self)

    def __matmul__(self, other):
        rhs = _ensure_tensor(other, self.dtype)
        track = _grad_enabled and (self.requires_grad or rhs.requires_grad)
        out = Tensor(
            np.asarray(np.matmul(self.data, rhs.data)),
            requires_grad=track,
            _children=(self, rhs),
            _op="@",
        )
        if track:
            def _backward():
                g = out.grad
                a, b = self.data, rhs.data
                if a.ndim == 1 and b.ndim == 1:
                    if self.requires_grad:
                        _accumulate_grad(self, g * b)
                    if rhs.requires_grad:
                        _accumulate_grad(rhs, g * a)
                elif a.ndim >= 2 and b.ndim == 1:
                    if self.requires_grad:
                        _accumulate_grad(self, np.expand_dims(g, axis=-1) * b)
                    if rhs.requires_grad:
                        gb = np.matmul(np.expand_dims(g, axis=-2), a).squeeze(axis=-2)
                        _accumulate_grad(rhs, gb)
                elif a.ndim == 1 and b.ndim >= 2:
                    if self.requires_grad:
                        ga = np.matmul(b, np.expand_dims(g, axis=-1)).squeeze(axis=-1)
                        _accumulate_grad(self, ga)
                    if rhs.requires_grad:
                        _accumulate_grad(
                            rhs, np.expand_dims(a, axis=-1) * np.expand_dims(g, axis=-2)
                        )
                else:
                    if self.requires_grad:
                        _accumulate_grad(self, np.matmul(g, np.swapaxes(b, -1, -2)))
                    if rhs.requires_grad:
                        _accumulate_grad(rhs, np.matmul(np.swapaxes(a, -1, -2), g))

            out._backward = _backward
        return out

    def __rmatmul__(self, other):
        return _ensure_tensor(other, self.dtype).__matmul__(self)

    def __pow__(self, exponent):
        exp = _ensure_tensor(exponent, self.dtype)
        track = _grad_enabled and (self.requires_grad or exp.requires_grad)
        out = Tensor(
            np.asarray(np.power(self.data, exp.data)),
            requires_grad=track,
            _children=(self, exp),
            _op="**",
        )
        if track:
            def _backward():
                if self.requires_grad:
                    if not exp.requires_grad and exp.ndim == 0 and exp.data.item() == 0:
                        _accumulate_grad(self, np.zeros_like(self.data))
                    else:
                        grad_base = out.grad * exp.data * np.power(self.data, exp.data - 1)
                        _accumulate_grad(self, grad_base)
                # Skip log(base) for constant powers so negative bases like x**2 don't give NaN.
                if exp.requires_grad:
                    _accumulate_grad(exp, out.grad * out.data * np.log(self.data))

            out._backward = _backward
        return out

    def __rpow__(self, base):
        return _ensure_tensor(base, self.dtype).__pow__(self)

    def exp(self):
        track = _grad_enabled and self.requires_grad
        out = Tensor(
            np.asarray(np.exp(self.data)),
            requires_grad=track,
            _children=(self,),
            _op="exp",
        )
        if track:
            def _backward():
                _accumulate_grad(self, out.grad * out.data)

            out._backward = _backward
        return out

    def log(self):
        track = _grad_enabled and self.requires_grad
        out = Tensor(
            np.asarray(np.log(self.data)),
            requires_grad=track,
            _children=(self,),
            _op="log",
        )
        if track:
            def _backward():
                _accumulate_grad(self, out.grad / self.data)

            out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out_data = np.asarray(self.data.sum(axis=axis, keepdims=keepdims))
        axes = _normalize_axes(axis, self.ndim)
        track = _grad_enabled and self.requires_grad
        out = Tensor(out_data, requires_grad=track, _children=(self,), _op="sum")
        if track:
            def _backward():
                g = out.grad
                if axes is not None and not keepdims:
                    g = np.expand_dims(g, axis=axes)
                _accumulate_grad(self, np.broadcast_to(g, self.shape))

            out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        out_data = np.asarray(self.data.mean(axis=axis, keepdims=keepdims))
        axes = _normalize_axes(axis, self.ndim)
        track = _grad_enabled and self.requires_grad
        out = Tensor(out_data, requires_grad=track, _children=(self,), _op="mean")
        if track:
            count = self.dtype.type(self.size // out.size)

            def _backward():
                g = out.grad / count
                if axes is not None and not keepdims:
                    g = np.expand_dims(g, axis=axes)
                _accumulate_grad(self, np.broadcast_to(g, self.shape))

            out._backward = _backward
        return out

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            new_shape = shape[0]
        else:
            new_shape = shape
        track = _grad_enabled and self.requires_grad
        out = Tensor(
            np.reshape(self.data, new_shape),
            requires_grad=track,
            _children=(self,),
            _op="reshape",
        )
        if track:
            def _backward():
                _accumulate_grad(self, np.reshape(out.grad, self.shape))

            out._backward = _backward
        return out

    def transpose(self, *axes):
        if len(axes) == 0:
            perm = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            raw = axes[0]
            perm = tuple(a if a >= 0 else a + self.ndim for a in raw)
        else:
            perm = tuple(a if a >= 0 else a + self.ndim for a in axes)

        out_data = np.transpose(self.data, perm)
        track = _grad_enabled and self.requires_grad
        out = Tensor(out_data, requires_grad=track, _children=(self,), _op="transpose")
        if track:
            inv_perm = []
            for idx in np.argsort(perm):
                inv_perm.append(int(idx))
            inv_perm = tuple(inv_perm)

            def _backward():
                _accumulate_grad(self, np.transpose(out.grad, inv_perm))

            out._backward = _backward
        return out

    def backward(self, gradient=None, retain_graph=False):
        if not self.requires_grad:
            raise RuntimeError(
                "Cannot call backward() on a Tensor with requires_grad=False."
            )

        if gradient is None:
            if self.size != 1:
                raise RuntimeError(
                    f"backward() can only be called implicitly on scalar outputs, "
                    f"got shape {self.shape}."
                )
            seed = np.ones_like(self.data)
        else:
            if isinstance(gradient, Tensor):
                seed = gradient.data
            else:
                seed = np.asarray(gradient, dtype=self.dtype)
            if seed.shape != self.shape:
                raise ValueError(
                    f"Gradient shape {seed.shape} does not match Tensor shape {self.shape}."
                )
            if seed.dtype != self.dtype:
                seed = seed.astype(self.dtype, copy=False)

        # Iterative post-order DFS avoids hitting Python's recursion limit on deep graphs.
        topo = []
        visited = set()
        stack = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)
            stack.append((node, True))
            for parent in node._prev:
                if id(parent) not in visited:
                    stack.append((parent, False))

        if self.grad is None:
            self.grad = np.array(seed, dtype=self.dtype, copy=True)
        else:
            self.grad += seed

        if retain_graph:
            for node in reversed(topo):
                if node.grad is not None:
                    node._backward()
        else:
            leaf_ids = set()
            for node in topo:
                if len(node._prev) == 0:
                    leaf_ids.add(id(node))
            root_id = id(self)

            for node in reversed(topo):
                if node.grad is not None:
                    node._backward()
                # Break closure reference cycles and drop intermediate grads right away.
                node._backward = _empty
                node._prev = ()
                node_id = id(node)
                if node_id not in leaf_ids and node_id != root_id:
                    node.grad = None
