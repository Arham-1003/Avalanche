import numpy as np

from .tensor import Tensor, _accumulate_grad, is_grad_enabled


def linear(x, weight, bias=None):
    out_data = np.matmul(x.data, weight.data)
    if bias is not None:
        out_data += bias.data

    bias_grad = bias is not None and bias.requires_grad
    track = is_grad_enabled() and (x.requires_grad or weight.requires_grad or bias_grad)
    children = (x, weight, bias) if bias is not None else (x, weight)
    out = Tensor(np.asarray(out_data), requires_grad=track, _children=children, _op="linear")

    if track:
        def _backward():
            g = out.grad
            if x.requires_grad:
                _accumulate_grad(x, np.matmul(g, weight.data.T))
            if weight.requires_grad:
                if x.ndim == 2:
                    _accumulate_grad(weight, np.matmul(x.data.T, g))
                else:
                    x_2d = x.data.reshape(-1, x.shape[-1])
                    g_2d = g.reshape(-1, g.shape[-1])
                    _accumulate_grad(weight, np.matmul(x_2d.T, g_2d))
            if bias is not None and bias.requires_grad:
                axes = tuple(range(g.ndim - 1))
                gb = g.sum(axis=axes) if axes else g
                _accumulate_grad(bias, gb)

        out._backward = _backward
    return out


def relu(x):
    zero = x.dtype.type(0)
    out_data = np.maximum(x.data, zero)
    track = is_grad_enabled() and x.requires_grad
    out = Tensor(out_data, requires_grad=track, _children=(x,), _op="relu")
    if track:
        def _backward():
            # Gradient is 0 when x <= 0 (matches PyTorch).
            _accumulate_grad(x, out.grad * (x.data > 0))

        out._backward = _backward
    return out


def log_softmax(x, axis=-1):
    # Shift by max first so exp() never overflows.
    shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    out_data = shifted - lse
    track = is_grad_enabled() and x.requires_grad
    out = Tensor(out_data, requires_grad=track, _children=(x,), _op="log_softmax")
    if track:
        def _backward():
            probs = np.exp(out.data)
            grad_sum = np.sum(out.grad, axis=axis, keepdims=True)
            _accumulate_grad(x, out.grad - probs * grad_sum)

        out._backward = _backward
    return out


def softmax(x, axis=-1):
    shifted = x.data - np.max(x.data, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    out_data = exps / np.sum(exps, axis=axis, keepdims=True)
    track = is_grad_enabled() and x.requires_grad
    out = Tensor(out_data, requires_grad=track, _children=(x,), _op="softmax")
    if track:
        def _backward():
            dot = np.sum(out.grad * out.data, axis=axis, keepdims=True)
            _accumulate_grad(x, out.data * (out.grad - dot))

        out._backward = _backward
    return out


def cross_entropy(logits, targets, reduction="mean"):
    if logits.ndim != 2:
        raise ValueError(
            f"cross_entropy expects 2D logits of shape (N, C), got {logits.shape}."
        )
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(
            f"Invalid reduction '{reduction}'. Expected 'mean', 'sum', or 'none'."
        )

    n, c = logits.shape
    raw_targets = targets.data if isinstance(targets, Tensor) else np.asarray(targets)
    idx = raw_targets.astype(np.int64, copy=False)
    if idx.shape != (n,):
        raise ValueError(f"cross_entropy expects targets of shape ({n},), got {idx.shape}.")
    if n > 0 and (np.any(idx < 0) or np.any(idx >= c)):
        raise IndexError(
            f"Target class indices must be in [0, {c}), got range [{idx.min()}, {idx.max()}]."
        )

    rows = np.arange(n)
    shifted = logits.data - np.max(logits.data, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - lse
    nll = -log_probs[rows, idx]

    if reduction == "mean":
        out_data = np.asarray(nll.mean(), dtype=logits.dtype)
    elif reduction == "sum":
        out_data = np.asarray(nll.sum(), dtype=logits.dtype)
    else:
        out_data = nll.astype(logits.dtype, copy=False)

    track = is_grad_enabled() and logits.requires_grad
    out = Tensor(out_data, requires_grad=track, _children=(logits,), _op="cross_entropy")
    if track:
        one = logits.dtype.type(1.0)
        n_val = logits.dtype.type(n)

        def _backward():
            grad = np.exp(log_probs)
            grad[rows, idx] -= one
            if reduction == "mean":
                grad = grad * (out.grad / n_val)
            elif reduction == "sum":
                grad = grad * out.grad
            else:
                grad = grad * out.grad[:, None]
            _accumulate_grad(logits, grad)

        out._backward = _backward
    return out


def _pair(val):
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def im2col(x, kh, kw, sh, sw, ph, pw):
    n, c, h, w = x.shape
    h_out = (h + 2 * ph - kh) // sh + 1
    w_out = (w + 2 * pw - kw) // sw + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            f"Invalid conv/pool output size ({h_out}, {w_out}) for input "
            f"({h}, {w}), kernel ({kh}, {kw}), stride ({sh}, {sw}), padding ({ph}, {pw})."
        )

    if ph > 0 or pw > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    else:
        x_pad = x

    win = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    win = win[:, :, ::sh, ::sw, :, :]
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(n * h_out * w_out, c * kh * kw)
    return cols, h_out, w_out


def col2im(cols, x_shape, kh, kw, sh, sw, ph, pw, h_out, w_out):
    n, c, h, w = x_shape
    dx_pad = np.zeros((n, c, h + 2 * ph, w + 2 * pw), dtype=cols.dtype)
    cols_6d = cols.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 1, 2, 4, 5)

    # Loop over kernel offsets instead of using slow np.add.at scatter.
    for i in range(kh):
        i_end = i + sh * h_out
        for j in range(kw):
            j_end = j + sw * w_out
            dx_pad[:, :, i:i_end:sh, j:j_end:sw] += cols_6d[:, :, :, :, i, j]

    if ph > 0 or pw > 0:
        return dx_pad[:, :, ph : ph + h, pw : pw + w]
    return dx_pad


def conv2d(x, weight, bias=None, stride=1, padding=0):
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError(
            f"conv2d expects 4D input and weight, got x={x.shape}, weight={weight.shape}."
        )
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    n, c_in, _, _ = x.shape
    c_out, w_cin, kh, kw = weight.shape
    if c_in != w_cin:
        raise ValueError(f"Channel mismatch: x has {c_in}, weight expects {w_cin}.")

    cols, h_out, w_out = im2col(x.data, kh, kw, sh, sw, ph, pw)
    w_col = weight.data.reshape(c_out, -1)
    out_2d = np.matmul(cols, w_col.T)
    if bias is not None:
        out_2d += bias.data
    out_data = out_2d.reshape(n, h_out, w_out, c_out).transpose(0, 3, 1, 2)
    out_data = np.ascontiguousarray(out_data)

    bias_grad = bias is not None and bias.requires_grad
    track = is_grad_enabled() and (x.requires_grad or weight.requires_grad or bias_grad)
    children = (x, weight, bias) if bias is not None else (x, weight)
    out = Tensor(out_data, requires_grad=track, _children=children, _op="conv2d")

    if track:
        saved_cols = cols if weight.requires_grad else None

        def _backward():
            dout_2d = out.grad.transpose(0, 2, 3, 1).reshape(n * h_out * w_out, c_out)
            if bias is not None and bias.requires_grad:
                _accumulate_grad(bias, dout_2d.sum(axis=0))
            if weight.requires_grad:
                grad_w = np.matmul(dout_2d.T, saved_cols).reshape(weight.shape)
                _accumulate_grad(weight, grad_w)
            if x.requires_grad:
                dcols = np.matmul(dout_2d, w_col)
                dx = col2im(dcols, x.shape, kh, kw, sh, sw, ph, pw, h_out, w_out)
                _accumulate_grad(x, dx)

        out._backward = _backward
    return out


def max_pool2d(x, kernel_size=2, stride=None, padding=0):
    if x.ndim != 4:
        raise ValueError(f"max_pool2d expects 4D input (N, C, H, W), got {x.shape}.")

    kh, kw = _pair(kernel_size)
    sh, sw = _pair(kernel_size if stride is None else stride)
    ph, pw = _pair(padding)
    n, c, h, w = x.shape
    h_out = (h + 2 * ph - kh) // sh + 1
    w_out = (w + 2 * pw - kw) // sw + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(f"Invalid max_pool2d output size ({h_out}, {w_out}).")

    # Fast reshape path when windows don't overlap and divide H, W evenly.
    fast = ph == 0 and pw == 0 and sh == kh and sw == kw and h % kh == 0 and w % kw == 0

    if fast:
        win = x.data.reshape(n, c, h_out, kh, w_out, kw)
        win = win.transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h_out, w_out, kh * kw)
    else:
        if ph > 0 or pw > 0:
            x_pad = np.pad(
                x.data,
                ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                mode="constant",
                constant_values=-np.inf,
            )
        else:
            x_pad = x.data
        win = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
        win = win[:, :, ::sh, ::sw, :, :].reshape(n, c, h_out, w_out, kh * kw)

    max_idx = np.argmax(win, axis=-1)
    out_data = np.take_along_axis(win, max_idx[..., None], axis=-1).squeeze(-1)
    out_data = np.ascontiguousarray(out_data)

    track = is_grad_enabled() and x.requires_grad
    out = Tensor(out_data, requires_grad=track, _children=(x,), _op="max_pool2d")

    if track:
        if fast:
            def _backward():
                dx_flat = np.zeros((n, c, h_out, w_out, kh * kw), dtype=x.dtype)
                np.put_along_axis(dx_flat, max_idx[..., None], out.grad[..., None], axis=-1)
                dx = dx_flat.reshape(n, c, h_out, w_out, kh, kw)
                dx = dx.transpose(0, 1, 2, 4, 3, 5).reshape(x.shape)
                _accumulate_grad(x, dx)
        else:
            pad_shape = (n, c, h + 2 * ph, w + 2 * pw)

            def _backward():
                dwin = np.zeros((n, c, h_out, w_out, kh * kw), dtype=x.dtype)
                np.put_along_axis(dwin, max_idx[..., None], out.grad[..., None], axis=-1)
                dwin_6d = dwin.reshape(n, c, h_out, w_out, kh, kw)
                dx_pad = np.zeros(pad_shape, dtype=x.dtype)
                for i in range(kh):
                    i_end = i + sh * h_out
                    for j in range(kw):
                        j_end = j + sw * w_out
                        dx_pad[:, :, i:i_end:sh, j:j_end:sw] += dwin_6d[:, :, :, :, i, j]
                if ph > 0 or pw > 0:
                    dx = dx_pad[:, :, ph : ph + h, pw : pw + w]
                else:
                    dx = dx_pad
                _accumulate_grad(x, dx)

        out._backward = _backward
    return out


def batch_norm2d(x, weight, bias, running_mean, running_var, training=True, momentum=0.1, eps=1e-5):
    if x.ndim != 4:
        raise ValueError(f"batch_norm2d expects 4D input (N, C, H, W), got {x.shape}.")

    n, c, h, w = x.shape
    m = n * h * w
    dtype = x.dtype.type
    eps_t = dtype(eps)

    if training:
        mean = x.data.mean(axis=(0, 2, 3), keepdims=True)
        x_hat = x.data - mean
        var = np.square(x_hat).mean(axis=(0, 2, 3), keepdims=True)
        inv_std = dtype(1.0) / np.sqrt(var + eps_t)
        x_hat *= inv_std

        # PyTorch uses unbiased variance for running_var updates.
        unbiased_var = var * dtype(m / (m - 1)) if m > 1 else var
        keep = dtype(1.0 - momentum)
        mom = dtype(momentum)
        running_mean[:] = keep * running_mean + mom * mean.reshape(-1)
        running_var[:] = keep * running_var + mom * unbiased_var.reshape(-1)
    else:
        mean = running_mean.reshape(1, c, 1, 1).astype(x.dtype, copy=False)
        var = running_var.reshape(1, c, 1, 1).astype(x.dtype, copy=False)
        inv_std = dtype(1.0) / np.sqrt(var + eps_t)
        x_hat = x.data - mean
        x_hat *= inv_std

    if weight is None:
        out_data = x_hat.copy()
    else:
        out_data = x_hat * weight.data.reshape(1, c, 1, 1)
    if bias is not None:
        out_data += bias.data.reshape(1, c, 1, 1)

    w_grad = weight is not None and weight.requires_grad
    b_grad = bias is not None and bias.requires_grad
    track = is_grad_enabled() and (x.requires_grad or w_grad or b_grad)
    children = tuple(t for t in (x, weight, bias) if t is not None)
    out = Tensor(np.ascontiguousarray(out_data), requires_grad=track, _children=children, _op="batch_norm2d")

    if track:
        inv_m = dtype(1.0 / m)

        def _backward():
            dout = out.grad
            if bias is not None and bias.requires_grad:
                _accumulate_grad(bias, dout.sum(axis=(0, 2, 3)))
            if weight is not None and weight.requires_grad:
                _accumulate_grad(weight, np.sum(dout * x_hat, axis=(0, 2, 3)))
            if x.requires_grad:
                if weight is None:
                    dx = dout.copy()
                else:
                    dx = dout * weight.data.reshape(1, c, 1, 1)
                if training:
                    sum_dx = np.sum(dx, axis=(0, 2, 3), keepdims=True)
                    sum_dx_x = np.sum(dx * x_hat, axis=(0, 2, 3), keepdims=True)
                    dx -= sum_dx * inv_m
                    dx -= x_hat * (sum_dx_x * inv_m)
                dx *= inv_std
                _accumulate_grad(x, dx)

        out._backward = _backward
    return out


def layer_norm(x, weight=None, bias=None, eps=1e-5):
    if x.ndim < 1:
        raise ValueError(f"layer_norm expects tensor with ndim >= 1, got {x.shape}.")

    dtype = x.dtype.type
    mean = x.data.mean(axis=-1, keepdims=True)
    x_hat = x.data - mean
    var = np.square(x_hat).mean(axis=-1, keepdims=True)
    inv_std = dtype(1.0) / np.sqrt(var + dtype(eps))
    x_hat *= inv_std

    if weight is None:
        out_data = x_hat.copy()
    else:
        out_data = x_hat * weight.data
    if bias is not None:
        out_data += bias.data

    w_grad = weight is not None and weight.requires_grad
    b_grad = bias is not None and bias.requires_grad
    track = is_grad_enabled() and (x.requires_grad or w_grad or b_grad)
    children = tuple(t for t in (x, weight, bias) if t is not None)
    out = Tensor(np.ascontiguousarray(out_data), requires_grad=track, _children=children, _op="layer_norm")

    if track:
        lead_axes = tuple(range(x.ndim - 1))

        def _backward():
            dout = out.grad
            if bias is not None and bias.requires_grad:
                gb = dout.sum(axis=lead_axes) if lead_axes else dout
                _accumulate_grad(bias, gb)
            if weight is not None and weight.requires_grad:
                gw = np.sum(dout * x_hat, axis=lead_axes) if lead_axes else dout * x_hat
                _accumulate_grad(weight, gw)
            if x.requires_grad:
                dx = dout.copy() if weight is None else dout * weight.data
                mean_dx = dx.mean(axis=-1, keepdims=True)
                mean_dx_x = np.mean(dx * x_hat, axis=-1, keepdims=True)
                dx -= mean_dx
                dx -= x_hat * mean_dx_x
                dx *= inv_std
                _accumulate_grad(x, dx)

        out._backward = _backward
    return out
