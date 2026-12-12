"""CPU sparse matrix products for fixed Stata design and exposure matrices."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

# The likelihood also runs on installations without the JAX extension API.
try:
    from jax.extend.core import Primitive
    from jax.interpreters import ad, batching, mlir
except ImportError:
    Primitive = None


FULL_AD = (
    Primitive is not None
    and hasattr(jax, "pure_callback")
    and hasattr(mlir, "register_lowering")
    and hasattr(mlir, "lower_fun")
    and hasattr(ad, "primitive_jvps")
    and hasattr(ad, "primitive_transposes")
    and hasattr(ad, "Zero")
    and hasattr(ad, "is_undefined_primal")
    and hasattr(batching, "primitive_batchers")
)


def _multiply(x, values, columns, rows, tvalues, tcolumns, trows, *, shape):
    out = jax.ShapeDtypeStruct((shape[0], *x.shape[1:]), x.dtype)

    def product(v, data, indices, indptr):
        matrix = csr_matrix(
            (np.asarray(data), np.asarray(indices), np.asarray(indptr)),
            shape=shape,
            copy=False,
        )
        result = matrix.dot(np.asarray(v).reshape(shape[1], -1))
        return result.reshape(out.shape).astype(out.dtype, copy=False)

    return jax.pure_callback(product, out, x, values, columns, rows)


def _abstract(x, *buffers, shape):
    return x.update(shape=(shape[0], *x.shape[1:]))


def _jvp(primals, tangents, *, shape):
    x, *buffers = primals
    # The design and interval lengths are fixed, including when a JAX
    # conditional materializes their zero tangents as ordinary arrays.
    dx = tangents[0]
    result = _matmul.bind(x, *buffers, shape=shape)
    if isinstance(dx, ad.Zero):
        return result, ad.Zero.from_primal_value(result)
    return result, _matmul.bind(dx, *buffers, shape=shape)


def _transpose(cotangent, x, *buffers, shape):
    dx = None
    if ad.is_undefined_primal(x):
        dx = (
            ad.Zero(x.aval)
            if isinstance(cotangent, ad.Zero)
            else _matmul.bind(
                cotangent, *buffers[3:], *buffers[:3], shape=shape[::-1]
            )
        )
    return (dx, None, None, None, None, None, None)


def _batch(args, axes, *, shape):
    x, *buffers = args
    axis, *fixed = axes
    if any(a is not None for a in fixed):
        raise ValueError(
            "Sparse hazard designs must be fixed across derivative directions"
        )
    # Multiply all directions together for Hessians and score matrices.
    x = jnp.moveaxis(x, axis, -1)
    return _matmul.bind(x, *buffers, shape=shape), x.ndim - 1


if FULL_AD:
    _matmul = Primitive("toehaz_fixed_sparse_product")
    _matmul.def_impl(_multiply)
    _matmul.def_abstract_eval(_abstract)
    mlir.register_lowering(
        _matmul, mlir.lower_fun(_multiply, multiple_results=False)
    )
    ad.primitive_jvps[_matmul] = _jvp
    ad.primitive_transposes[_matmul] = _transpose
    batching.primitive_batchers[_matmul] = _batch


@jax.tree_util.register_pytree_node_class
class SparseMap:
    """Pass CSR buffers as inputs to avoid retaining the sample."""

    def __init__(self, matrix):
        self.shape = matrix.shape
        self.buffers = tuple(
            jnp.asarray(v)
            for a in (matrix, matrix.T.tocsr())
            for v in (a.data, a.indices, a.indptr)
        )

    def tree_flatten(self):
        return self.buffers, self.shape

    @classmethod
    def tree_unflatten(cls, shape, buffers):
        instance = cls.__new__(cls)
        instance.shape, instance.buffers = shape, buffers
        return instance

    def __call__(self, x):
        return _matmul.bind(x, *self.buffers, shape=self.shape)

    def transpose(self, x):
        return _matmul.bind(
            x, *self.buffers[3:], *self.buffers[:3], shape=self.shape[::-1]
        )


def operators(eq, design, wrap):
    """Build sparse products for suitable baseline and exposure matrices."""
    baseline = integral = None
    if design.size >= 100000:
        host = np.asarray(design)
        if np.count_nonzero(host) < host.size / 4:
            baseline = wrap(csr_matrix(host))
    if "cell_bands" in eq and eq["width"].size >= 10000:
        n, m = eq["fail"].size, len(eq["cell_bands"])
        owner = np.asarray(eq["owner"])
        # Positive-length segments are already in subject order. Empty rows
        # retain subjects whose time at risk is zero.
        dtype = (
            np.int64
            if max(n, m, owner.size) > np.iinfo(np.int32).max
            else np.int32
        )
        row = np.empty(n + 1, dtype=dtype)
        row[0] = 0
        np.cumsum(np.bincount(owner, minlength=n), out=row[1:])
        exposure = csr_matrix(
            (np.asarray(eq["width"]), np.asarray(eq["segment"]), row),
            shape=(n, m),
        )
        integral = wrap(exposure)
    return baseline, integral


def attach(eq, design):
    if FULL_AD and jax.default_backend() == "cpu":
        baseline, integral = operators(eq, design, SparseMap)
        if baseline is not None:
            eq["baseline_product"] = baseline
        if integral is not None:
            eq["exposure_product"] = integral
