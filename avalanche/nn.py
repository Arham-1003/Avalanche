import numpy as np

from . import functional as F
from .tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data, requires_grad=True, dtype=None):
        super().__init__(data, requires_grad=requires_grad, dtype=dtype)


class Module:
    training = True

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Subclasses of Module must implement forward().")

    def named_parameters(self, prefix=""):
        seen = set()
        results = []

        def _visit(obj, cur):
            if isinstance(obj, Parameter):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    results.append((cur, obj))
            elif isinstance(obj, Module):
                for key, val in obj.__dict__.items():
                    name = f"{cur}.{key}" if cur else key
                    _visit(val, name)
            elif isinstance(obj, (list, tuple)):
                for i, item in enumerate(obj):
                    name = f"{cur}.{i}" if cur else str(i)
                    _visit(item, name)
            elif isinstance(obj, dict):
                for key, item in obj.items():
                    name = f"{cur}.{key}" if cur else str(key)
                    _visit(item, name)

        _visit(self, prefix)
        return results

    def parameters(self):
        return [param for _, param in self.named_parameters()]

    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()

    def train(self, mode=True):
        visited = set()

        def _set_mode(obj):
            if isinstance(obj, Module):
                if id(obj) in visited:
                    return
                visited.add(id(obj))
                obj.training = bool(mode)
                for val in obj.__dict__.values():
                    _set_mode(val)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _set_mode(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _set_mode(item)

        _set_mode(self)
        return self

    def eval(self):
        return self.train(False)

    def named_buffers(self, prefix=""):
        seen = set()
        results = []

        def _visit(obj, cur):
            if isinstance(obj, Module):
                if id(obj) in seen:
                    return
                seen.add(id(obj))
                bufs = obj.__dict__.get("_buffers")
                if isinstance(bufs, dict):
                    for key, arr in bufs.items():
                        full = f"{cur}.{key}" if cur else key
                        results.append((full, arr))
                for key, val in obj.__dict__.items():
                    if key == "_buffers":
                        continue
                    name = f"{cur}.{key}" if cur else key
                    _visit(val, name)
            elif isinstance(obj, (list, tuple)):
                for i, item in enumerate(obj):
                    name = f"{cur}.{i}" if cur else str(i)
                    _visit(item, name)
            elif isinstance(obj, dict):
                for key, item in obj.items():
                    name = f"{cur}.{key}" if cur else str(key)
                    _visit(item, name)

        _visit(self, prefix)
        return results

    def state_dict(self):
        state = {}
        for name, param in self.named_parameters():
            state[name] = param.data.copy()
        for name, buf in self.named_buffers():
            state[name] = buf.copy()
        return state

    def load_state_dict(self, state):
        params = dict(self.named_parameters())
        bufs = dict(self.named_buffers())
        expected = set(params.keys()) | set(bufs.keys())
        given = set(state.keys())
        if expected != given:
            missing = sorted(expected - given)
            unexpected = sorted(given - expected)
            raise KeyError(
                f"State dict key mismatch (missing={missing}, unexpected={unexpected})."
            )

        for name, param in params.items():
            arr = np.asarray(state[name], dtype=param.dtype)
            if arr.shape != param.shape:
                raise ValueError(
                    f"Shape mismatch for parameter '{name}': expected {param.shape}, got {arr.shape}."
                )
            param.data = arr.copy()

        for name, buf in bufs.items():
            arr = np.asarray(state[name], dtype=buf.dtype)
            if arr.shape != buf.shape:
                raise ValueError(
                    f"Shape mismatch for buffer '{name}': expected {buf.shape}, got {arr.shape}."
                )
            buf[:] = arr


class Sequential(Module):
    def __init__(self, *layers):
        self.training = True
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, idx):
        return self.layers[idx]

    def __iter__(self):
        return iter(self.layers)


class Linear(Module):
    # Weight shape is (in_features, out_features) so forward skips transposing W.
    def __init__(self, in_features, out_features, bias=True, init="kaiming", dtype=np.float32, rng=None):
        self.training = True
        self.in_features = in_features
        self.out_features = out_features
        gen = rng if rng is not None else np.random.default_rng()

        init_name = init.lower()
        if init_name in ("kaiming", "he"):
            std = np.sqrt(2.0 / in_features)
            w = gen.normal(0.0, std, size=(in_features, out_features))
        elif init_name in ("xavier", "glorot"):
            std = np.sqrt(2.0 / (in_features + out_features))
            w = gen.normal(0.0, std, size=(in_features, out_features))
        elif init_name == "xavier_uniform":
            limit = np.sqrt(6.0 / (in_features + out_features))
            w = gen.uniform(-limit, limit, size=(in_features, out_features))
        else:
            raise ValueError(
                f"Unknown init='{init}'. Expected 'kaiming', 'he', 'xavier', 'glorot', or 'xavier_uniform'."
            )

        self.weight = Parameter(w.astype(dtype, copy=False), dtype=dtype)
        self.bias = Parameter(np.zeros(out_features, dtype=dtype), dtype=dtype) if bias else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class ReLU(Module):
    def __init__(self):
        self.training = True

    def forward(self, x):
        return F.relu(x)


class Softmax(Module):
    def __init__(self, axis=-1):
        self.training = True
        self.axis = axis

    def forward(self, x):
        return F.softmax(x, axis=self.axis)


class CrossEntropyLoss(Module):
    def __init__(self, reduction="mean"):
        self.training = True
        self.reduction = reduction

    def forward(self, logits, targets):
        return F.cross_entropy(logits, targets, reduction=self.reduction)


class Conv2D(Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        bias=True,
        init="kaiming",
        dtype=np.float32,
        rng=None,
    ):
        self.training = True
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = F._pair(kernel_size)
        self.stride = F._pair(stride)
        self.padding = F._pair(padding)

        kh, kw = self.kernel_size
        fan_in = in_channels * kh * kw
        fan_out = out_channels * kh * kw
        gen = rng if rng is not None else np.random.default_rng()

        init_name = init.lower()
        if init_name in ("kaiming", "he"):
            std = np.sqrt(2.0 / fan_in)
            w = gen.normal(0.0, std, size=(out_channels, in_channels, kh, kw))
        elif init_name in ("xavier", "glorot"):
            std = np.sqrt(2.0 / (fan_in + fan_out))
            w = gen.normal(0.0, std, size=(out_channels, in_channels, kh, kw))
        else:
            raise ValueError(
                f"Unknown init='{init}'. Expected 'kaiming', 'he', 'xavier', or 'glorot'."
            )

        self.weight = Parameter(w.astype(dtype, copy=False), dtype=dtype)
        self.bias = Parameter(np.zeros(out_channels, dtype=dtype), dtype=dtype) if bias else None

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class MaxPool2D(Module):
    def __init__(self, kernel_size=2, stride=None, padding=0):
        self.training = True
        self.kernel_size = F._pair(kernel_size)
        self.stride = self.kernel_size if stride is None else F._pair(stride)
        self.padding = F._pair(padding)

    def forward(self, x):
        return F.max_pool2d(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)


class BatchNorm2d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, dtype=np.float32):
        self.training = True
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(np.ones(num_features, dtype=dtype), dtype=dtype)
        self.bias = Parameter(np.zeros(num_features, dtype=dtype), dtype=dtype)
        self._buffers = {
            "running_mean": np.zeros(num_features, dtype=dtype),
            "running_var": np.ones(num_features, dtype=dtype),
        }

    @property
    def running_mean(self):
        return self._buffers["running_mean"]

    @property
    def running_var(self):
        return self._buffers["running_var"]

    def forward(self, x):
        return F.batch_norm2d(
            x,
            self.weight,
            self.bias,
            self._buffers["running_mean"],
            self._buffers["running_var"],
            training=self.training,
            momentum=self.momentum,
            eps=self.eps,
        )


class Flatten(Module):
    def __init__(self, start_dim=1):
        self.training = True
        self.start_dim = start_dim

    def forward(self, x):
        dim = self.start_dim if self.start_dim >= 0 else x.ndim + self.start_dim
        return x.reshape(x.shape[:dim] + (-1,))


class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5, dtype=np.float32):
        self.training = True
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = Parameter(np.ones(normalized_shape, dtype=dtype), dtype=dtype)
        self.bias = Parameter(np.zeros(normalized_shape, dtype=dtype), dtype=dtype)

    def forward(self, x):
        return F.layer_norm(x, self.weight, self.bias, eps=self.eps)


class MultiHeadSelfAttention(Module):
    def __init__(self, embed_dim, num_heads, bias=True, causal=False, dtype=np.float32, rng=None):
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})."
            )
        self.training = True
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = float(1.0 / np.sqrt(self.head_dim))
        self.causal = causal

        gen = rng if rng is not None else np.random.default_rng()
        self.q_proj = Linear(embed_dim, embed_dim, bias=bias, init="xavier", dtype=dtype, rng=gen)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias, init="xavier", dtype=dtype, rng=gen)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias, init="xavier", dtype=dtype, rng=gen)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias, init="xavier", dtype=dtype, rng=gen)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(f"MultiHeadSelfAttention expects 3D input (B, T, D), got {x.shape}.")
        b, t, d = x.shape
        h = self.num_heads
        dk = self.head_dim

        q = self.q_proj(x).reshape(b, t, h, dk).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, h, dk).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, h, dk).transpose(0, 2, 1, 3)

        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        if self.causal:
            mask = np.triu(np.full((t, t), -1e9, dtype=x.dtype), k=1)
            scores = scores + Tensor(mask, requires_grad=False)

        attn = F.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
        return self.out_proj(out)


class TransformerEncoderBlock(Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=2, causal=False, dtype=np.float32, rng=None):
        self.training = True
        gen = rng if rng is not None else np.random.default_rng()
        hidden = embed_dim * mlp_ratio
        self.ln1 = LayerNorm(embed_dim, dtype=dtype)
        self.attn = MultiHeadSelfAttention(
            embed_dim, num_heads, bias=True, causal=causal, dtype=dtype, rng=gen
        )
        self.ln2 = LayerNorm(embed_dim, dtype=dtype)
        self.fc1 = Linear(embed_dim, hidden, init="kaiming", dtype=dtype, rng=gen)
        self.fc2 = Linear(hidden, embed_dim, init="xavier", dtype=dtype, rng=gen)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.relu(self.fc1(self.ln2(x))))
        return x
