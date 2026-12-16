r"""
======================================================================
Sample-based quantum diagonalization of general Pauli-sum Hamiltonians
======================================================================

.. currentmodule:: rqutils.sqd

Overview
========

SQD is an algorithm for finding an approximate ground eigenpair of a very large (computationally
intractable) Hamiltonian by projecting it onto a subspace. In our case, the Hamiltonian is expressed
as a linear combination of Pauli strings, and the subspace is identified from a (possibly redundant)
set of bitstrings (states).

Typically, the projected Hamiltonian is itself still too large to be stored in memory as a matrix,
requiring some matrix-free method to solve the eigenvalue problem. The technical challenge is then
threefold:

- Extracting the set :math:`S` of unique bitstrings from the input list.
- Computing (on the fly) the matrix elements :math:`\langle j | Q | k \rangle` for all
  :math:`j, k \in S` for each term :math:`Q` of the Hamiltonian.
- Solving the eigenvalue problem.

The first point will have to be done with ``np.unique`` or an equivalent accelerated function. For
the last point, we can use the `ground_locg` solver provided in this package, which takes a
matrix-vector application function and an initial-guess vector as inputs. The central task here is
thus providing the matvec function that covers the second point.

Usage examples can be found at
`examples/sqd.py <https://github.com/UTokyo-ICEPP/rqutils/tree/main/examples/sqd.py>`__.

Algorithm
=========

The algorithm takes advantage of the symplectic representation of Pauli strings. A term in the
Hamiltonian is a product of a real coefficient :math:`\alpha` and a Pauli string :math:`Q`. In the
symplectic representation,

.. math::

    \alpha Q = \alpha (-i)^{xz} \left(Z^{z_{n-1}} \otimes \cdots Z^{z_{0}}\right)
                                  \left(X^{x_{n-1}} \otimes \cdots X^{x_{0}}\right)

where :math:`x` (X signature) and :math:`z` (Z signature) are binary vectors of length :math:`n`
(number of qubits) and :math:`xz` represents their inner product. For a given bitstring
:math:`s = [s_{n-1}, \dots, s_{0}]`, the X signature of the Hamiltonian term determines the
existence and location of the matrix element, and the Z signature gives the sign.

In the preparation stage of the algorithm, the terms of the input Hamiltonian are grouped by the X
signature (for example, XIZ and YZI will belong to the same group). For each X signature, there will
be multiple Z signatures and the corresponding phased coefficients (:math:`\alpha (-i)^{xz}` above).
The X and Z signatures are bit-packed into arrays of 8-bit integers.

The input states are then sorted and similarly bit-packed to allow bitwise operations between the
states and the X/Z signatures. The resulting array :math:`S = [s^{0}, \dots, s^{N-1}]` is the basis
on which the Hamiltonian is projected. We then define the initial one-hot vector of length :math:`N`
as the input to the LOBPCG function.

Let :math:`J` be the number of distinct X signatures in the Hamiltonian, and :math:`K^{(j)}` be the
number of Z signatures and coefficients associated with the :math:`j` th X signature. The
matrix-vector operation to be passed to the solver acts on the length-:math:`N` vector :math:`v` of
coefficients as

.. math::

    v' = \sum_{j=1}^{J} \left( \sum_{k=1}^{K^{(j)}} \alpha^{(j,k)} (-i)^{x^{(j)}z^{(j,k)}}
                                            D[z^{(j,k)}] \right) \circ B[x^{(j)}](v).

The operation

.. math::

    w = B[x](v)

consists of the following steps:

#. Compute the source state :math:`t^{i} \leftarrow s^{i} \oplus x` of :math:`w^{i}`.
#. If a source index :math:`j^{i}` exists such that :math:`s^{j^{i}} = t^{i}`,
   :math:`w^{i} \leftarrow v^{j^{i}}`. Otherwise :math:`w^{i} \leftarrow 0`.

The operation :math:`D[z]` is a diagonal operation that applies a sign factor to each vector entry:

.. math::

    D[z](w^{i}) = (-1)^{zs^{i}} w^{i}.

Caching
-------

In the expressions above, source indices :math:`[j^{i}]` and sign factors :math:`[(-1)^{zs^{i}}]` do
not depend on the coefficient vector :math:`v` and can be determined once :math:`S` is given. In
fact, the composition of the sign factors with the coefficients

.. math::

    C^{(j)} = \sum_{k=1}^{K^{(j)}} \alpha^{(j,k)} (-i)^{x^{(j)}z^{(j,k)}} [(-1)^{z^{(j,k)}s^{i}}]

is entirely static in the same way. It is therefore possible to consider caching these vectors and
reusing them in the repeated call to the matrix-vector function. There is however a tradeoff between
the compute time and memory footprint, as is always the case with caching.

Concretely, caching the source indices :math:`[j^{i}]` requires :math:`4 J N` bytes of memory,
assuming :math:`N \leq 2^{31}` (which is actually the hard limit set by other constraints; see the
next section) and therefore 32-bit (4-byte) integers are used for vector indexing. Caching the sign
bits will require :math:`\kappa N` bytes, where

.. math::

    \kappa = \left\lceil \frac{\sum_{j} K^{(j)}}{8} \right\rceil

is the number of bytes required to pack the sign bits for each vector entry. This "dense" packing
however may cause inefficiencies in computation that defeats the purpose of caching. For a more
straightforward caching, the memory requirement is inflated to :math:`\bar{\kappa} J N` bytes, where

.. math::

    \bar{\kappa} = \left\lceil \frac{\max_{j} K^{(j)}}{8} \right\rceil.

If the entire composition of the coefficients are cached instead of the sign bits, :math:`8 J N` or
:math:`16 J N` bytes are used, depending on whether the vector is real or complex (i.e., if there
are terms in the Hamiltonian with odd numbers of Ys).

Given that identifying :math:`[j^{i}]` is an expensive operation, while the other diagonal
operations are not, the default behavior of this function is to cache only the source indices.
Note however that there are cases when further caching can actually be advantageous also in terms of
memory. This is because :math:`S` will not be used after caching both the source indices and sign
bits / coefficient sums. Since :math:`S` occupies :math:`\left\lceil n/8 \right\rceil N` bytes of
memory, caching setting should be adjusted according to the values of :math:`n` and
:math:`\{K^{(j)}\}_j`.

Distributed arrays and scaling limits
=====================================

When the SQD function is called within a context where the global mesh is set via
``jax.set_mesh(mesh)``, the state vector is distributed (sharded) among the devices in the mesh,
and accordingly all arrays with an axis with size :math:`N` follow the same sharding. Even the most
aggressive caching strategy described above will be possible this way.

However, there is a limit to scaling in :math:`N` (SQD subspace dimension) imposed by the need to
sort the states list during the initial uniquification, and also whenever the source indices for an
X signature is computed. At the moment, sorting must take place within a single device, with at most
:math:`2^{32}` elements involved. Furthermore, source indices identification sorts through a stack of
two state lists. Therefore, the maximum achievable :math:`N` is :math:`2^{31}`. A comparable limit
is set by the GPU memory, which is at most O(100)GB per device as of mid-2026.

When the source indices are cached but neither the sign bits nor the diagonals are, the state list
:math:`S` will also be sharded after the computation of the source indices are done.

SQD API
=======

.. autofunction:: sqd
.. autofunction:: hproj
"""

import functools
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Number
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, get_abstract_mesh
from jax.sharding import PartitionSpec as P
from numpy.typing import NDArray
from scipy.sparse import coo_array, csr_array

from rqutils.ground_locg import ground_locg
from rqutils.paulis.symplectic import PauliSumXZ

type HamiltonianInput = PauliSumXZ | tuple[Sequence[str], Sequence[Number]]
try:
    from qiskit.quantum_info import SparsePauliOp

    HamiltonianInput |= SparsePauliOp
except ImportError:
    pass
type Vector = np.ndarray[tuple[int], np.dtype[np.inexact]]
type StateList = np.ndarray[tuple[int, int], np.dtype[np.uint8]]
type PackedStateList = np.ndarray[tuple[int, int], np.dtype[np.uint8]]


@dataclass(frozen=True)
class SQDOptions:
    return_eigvec: bool = True
    """Whether to return the eigenvector (coefficients and unique state bitstrings)."""
    return_niter: bool = False
    """Whether to return the number iterations required for LOCG convergence."""
    cache_strategy: tuple[int, int] = (1, 0)
    """Switches for caching the results of source indices and sign bits / diagonals.
       See the module documentation for the detailed discussion of the resource tradeoff involved."""
    shard_bundle: int = 1
    """Number of input vector shards to bundle together in X-cached apply_h.
       Ignored unless cache_strategy=(1, *)."""
    xsource_bundle: int = 1
    """Number of remote shards of the states array to compare with the local shard at once when
       computing source indices on multiple devices. Must divide the number of devices. Larger
       values reduce the number of sorts, at the cost of memory proportional to the value.
       Ignored on a single device. If set to 0, all shards are staged (effectively results in an 
       all_gather)."""
    locg_maxiter: int = 1000
    """LOCG maximum iterations."""
    locg_tol: float | None = None
    """LOCG convergence tolerance."""


def sqd(
    hamiltonian: HamiltonianInput,
    states: StateList,
    states_size: int | None = None,
    options: SQDOptions | dict[str, Any] | None = None,
) -> float | tuple[float, Vector, StateList]:
    r"""Perform a sample-based quantum diagonalization of the Hamiltonian.

    The Hamiltonian can be given in three different forms:

    * A tuple of two lists, where the first list enumerates the Pauli strings :math:`Q` as strs and
      the second contains the coefficients :math:`\alpha`.
    * Qiskit SparsePauliOp
    * PauliSumXZ (From :mod:`rqutils.paulis.symplectic`)

    States must have binary values and can be passed as an array of integers or booleans.

    Internally, the states are bit-packed and represented by :math:`\lceil (n+1)/8 \rceil`
    ``uint8`` s, where the extra bit is placed at position 0 and serves as the indicator for
    spurious (fill-in) entries. Accordingly, the PauliSumXZ representation of the Hamiltonian must
    be made with ``add_padding=True``.

    Cache level is a 2-tuple where the first element specifies the caching of the source indices
    (0=no caching, 1=cached) and the second specifies the caching of the diagonal elements (0=no
    caching, 1=cache sign bits, 2=cache diagonals).

    Args:
        hamiltonian: Hamiltonian to be projected and diagonalized.
        states: Binary array of computational basis states to project the Hamiltonian onto. Shape
            (subspace_dim, num_qubits).
        states_size: Fix the size of the states array used in computation to the specified value so
            that compilation is not triggered at each call with slightly different array sizes.
        options: Execution options.

    Returns:
        Calculated ground state energy, or a tuple of energy, ground state vector, and sorted
        uniquified states (if return_eigvec=True).
    """
    if isinstance(options, dict):
        options = SQDOptions(**options)

    if states_size is None:
        states_size = states.shape[0]
    if states_size < states.shape[0]:
        raise ValueError("states_size smaller than the states array length")
    if not isinstance(hamiltonian, PauliSumXZ):
        hamiltonian = PauliSumXZ.from_paulisum(hamiltonian, force_real=True, add_padding=True)

    if not (mesh := get_abstract_mesh()).empty and (resid := states_size % mesh.size) != 0:
        logdebug("Adjusting states_size to make the array divisible by %d", mesh.size)
        states_size += mesh.size - resid

    # Need an extra left zero bit to distinguish fill-in states from the inputs after
    # unique(..., size=X, fill_value=255)
    # We need to insert the bit with pad() at this point because packbits() fills from the left
    # Perhaps write a new ufunc if this becomes too slow for very large input?
    states_p = np.packbits(np.pad(states.astype(np.uint8), {1: (1, 0)}), axis=1)

    logdebug("Starting SQD with array size %s", states_size)
    start = time.time()
    result = run_sqd(hamiltonian, states_p, states_size, options)
    loginfo("Found ground eigenpair in %f seconds.", time.time() - start)
    eigval = float(result[0])
    if not options.return_eigvec and not options.return_niter:
        return eigval

    retval = (eigval,)
    if options.return_eigvec:
        eigvec, states_u = result[1:3]
        if mesh.size > 1:
            eigvec = jax.reshard(eigvec, P(None))
            states_u = jax.reshard(states_u, P(None, None))
        # Fill-in entries are not necessarily at the end if the states were uniquified shard-wise
        valid = np.asarray(states_u[:, 0]) >> 7 == 0
        basis_states = np.unpackbits(np.asarray(states_u)[valid], axis=-1)[
            :, 1 : 1 + states.shape[1]
        ]
        retval += (np.array(eigvec)[valid], basis_states)
    if options.return_niter:
        retval += (result[-1],)
    return retval


def hproj(
    hamiltonian: HamiltonianInput, states: StateList, unique_states: bool = False
) -> csr_array:
    r"""Return the Hamiltonian projected onto the given subspace.

    The Hamiltonian can be given in three different forms:

    * A tuple of two lists, where the first list enumerates the Pauli strings :math:`Q` as strs and
      the second contains the coefficients :math:`\alpha`.
    * Qiskit SparsePauliOp
    * PauliSumXZ (From :mod:`rqutils.paulis.symplectic`)

    States must have binary values and can be passed as an array of integers or booleans.

    Args:
        hamiltonian: Hamiltonian to be projected and diagonalized.
        states: Binary array of computational basis states to project the Hamiltonian onto. Shape
            (subspace_dim, num_qubits).
        unique_states: Whether the states can be assumed to be already uniquified and sorted.

    Returns:
        The projected Hamiltonian as a sparse matrix.
    """
    if not isinstance(hamiltonian, PauliSumXZ):
        hamiltonian = PauliSumXZ.from_paulisum(hamiltonian, add_padding=True)
    if not unique_states:
        states = np.unique(states, axis=0)
    states_p = np.packbits(states, axis=1)

    @jax.jit
    def cols_elems(_hamiltonian, _states_p):
        def get_from_one(_, ham):
            columns = get_xsource(ham[0], _states_p)
            diagonals = get_diagonal(ham[1], ham[2], _states_p)
            return None, (columns, diagonals)

        return jax.lax.scan(get_from_one, None, _hamiltonian.arrays)[1]

    columns, elements = cols_elems(hamiltonian, states_p)
    valid = columns != -1
    rows = np.tile(np.arange(states.shape[0])[None, :], (columns.shape[0], 1))[valid]
    data = np.array(elements[valid])
    cols = np.array(columns[valid])
    return csr_array(coo_array((data, (rows, cols))))


@jax.jit(static_argnames=["states_size", "options", "log_level"])
def run_sqd(
    hamiltonian: PauliSumXZ,
    states_p: PackedStateList,
    states_size: int,
    options: SQDOptions | None = None,
    log_level: int = logging.INFO,
) -> tuple[float] | tuple[float, jax.Array, jax.Array, int]:
    """JIT-compiled part of the SQD function."""
    mesh = get_abstract_mesh()
    axis_names = mesh.axis_names

    if options is None:
        options = SQDOptions()

    if options.cache_strategy[0] > 0 and mesh.size > 1 and states_p.shape[0] % mesh.size == 0:
        spec = jax.typeof(states_p).sharding.spec
        if len(spec) == 0 or spec[0] is None:
            logdebug("Resharding states_p over axes %s", axis_names)
            states_p = jax.reshard(states_p, P(axis_names, None))

    logdebug("Uniquifying states (size %s)", states_size)
    states_u = uniquify_states(states_p, states_size)

    if options.cache_strategy[0] > 0:
        logdebug("Precomputing xsources")
        xsources = get_xsources(hamiltonian.x, states_u, bundle=options.xsource_bundle)

    if options.cache_strategy[1] == 1:
        logdebug("Precomputing sign bits of diagonals")
        diag_signs = jax.lax.scan(
            lambda _, z: (None, get_diag_signs(z, states_u)), None, hamiltonian.z
        )[1]

    elif options.cache_strategy[1] == 2:
        logdebug("Precomputing diagonals")
        diagonals = jax.lax.scan(
            lambda _, v: (None, get_diagonal(v[0], v[1], states_u)),
            None,
            (hamiltonian.z, hamiltonian.c),
        )[1]

    match options.cache_strategy:
        case (0, 0):
            matvec = functools.partial(apply_h, bundle=options.xsource_bundle)
            args = (hamiltonian.x, hamiltonian.z, hamiltonian.c, states_u)
        case (0, 1):
            matvec = functools.partial(apply_h_s_cached, bundle=options.xsource_bundle)
            args = (hamiltonian.x, states_u, diag_signs, hamiltonian.c)
        case (0, 2):
            matvec = functools.partial(apply_h_z_cached, bundle=options.xsource_bundle)
            args = (hamiltonian.x, states_u, diagonals)
        case (1, 0):
            matvec = apply_h_x_cached
            args = (xsources, hamiltonian.z, hamiltonian.c, states_u)
            in_specs = (
                P(None, axis_names),
                P(None, None, None),
                P(None, None),
                P(axis_names, None),
            )
        case (1, 1):
            matvec = apply_h_xs_cached
            args = (xsources, diag_signs, hamiltonian.c)
            in_specs = (P(None, axis_names), P(None, axis_names, None), P(None, None))
        case (1, 2):
            matvec = apply_h_xz_cached
            args = (xsources, diagonals)
            in_specs = (P(None, axis_names), P(None, axis_names))

    if options.cache_strategy[0] == 1:
        matvec = make_x_cached_matvec(matvec, in_specs, bundle=options.shard_bundle)

    def vinit_from_min_diag():
        if options.cache_strategy[1] == 2:
            diagonal = diagonals[0]
        else:
            diagonal = get_diagonal(hamiltonian.z[0], hamiltonian.c[0], states_u).real
        # Set the fill-in components to the maximum value so that argmin only sees the valid entries
        diagonal = jnp.where(states_u[:, 0] == 255, np.inf, diagonal)
        return jnp.argmin(diagonal)

    def vinit_nodiag():
        # TODO: Come up with a way to find a good vinit when there is no diagonal term
        return 0

    if log_level <= logging.DEBUG and jax.process_index() == 0:
        jax.debug.print(
            "Vinit source: {} (0=nodiag, 1=from_min_diag)",
            jnp.all(hamiltonian.x[0] == 0).astype(jnp.int32)
        )

    vinit = jax.lax.cond(jnp.all(hamiltonian.x[0] == 0), vinit_from_min_diag, vinit_nodiag)

    eigval, eigvec, niter = ground_locg(
        matvec,
        vinit,
        args=args,
        maxiter=options.locg_maxiter,
        tol=options.locg_tol,
        vspace=(states_size, hamiltonian.c.dtype),
        log_level=log_level,
    )
    result = (eigval,)

    if options.return_eigvec:
        if mesh.size > 1:
            @jax.shard_map(in_specs=(P(axis_names, None),), out_specs=P())
            def get_subspace_dim(block):
                # (block size) if fill is not in block, 0 if block is all fill, some other value
                # if the boundary is in the block. There is only one such block.
                idx = jnp.searchsorted(block[:, 0] >> 7, 1)
                return jax.lax.psum(idx, axis_names)

            subspace_dim = get_subspace_dim(states_u)
        else:
            subspace_dim = jnp.searchsorted(states_u[:, 0] >> 7, 1)
        result += (eigvec, states_u, subspace_dim)

    if options.return_niter:
        result += (niter,)

    return result


@jax.jit(static_argnames=['is_valid'])
def match_indices(
    needles: jax.Array,
    haystack: jax.Array,
    is_valid: Callable | None = None
) -> jax.Array:
    r"""Find elements in haystack that match those in needles and return their indices.
    
    Let `S` and `T` be the needles and haystack arrays, and `U = S || T` is their
    concatenation. Let `J` be the output array of indices. We perform a stable sort of `U` along
    with indices from `0` to `|S| + |T|` (equivalently, do a sort and an argsort of `U`). Let `P`
    and `I` the sorted array and indices. Then, for each index `m` into `S`, if `I[k] == m` and
    `P[k] == P[k+1]`, we have `T[I[k+1] - |S|] == S[m]` and therefore `J[m] = I[k+1] - |S|`. For `m`
    where no such match is found, we set `J[m] = -1`.

    Both `S` and `T` must be valid-unique arrays, i.e. arrays whose valid elements are unique but
    can contain an arbitrary number of invalid elements.

    Args:
        needles: Valid-unique array of elements search.
        haystack: Valid-unique array of elements to search from.
        is_valid: Function to determine the validity of the elements.

    Returns:
        Indices of the elements of the haystack that match the elements of needles.
    """
    m, num_keys = needles.shape
    iota = jax.lax.iota(np.int32, m + haystack.shape[0])
    joined = jnp.concatenate([needles, haystack], axis=0)  # U
    *keys, args = jax.lax.sort(tuple(joined.T) + (iota,), num_keys=num_keys)  # args is I
    keys = jnp.stack(keys, axis=1)  # P
    hit = (
        is_valid(keys[:-1])
        & jnp.all(jnp.equal(keys[:-1], keys[1:]), axis=1)  # P[k] == P[k+1]
    )
    # Use full_like to inherit sharding spec etc.
    indices = jnp.full_like(needles, -1, shape=(m,), dtype=np.int32)
    target = jnp.where(hit, args[:-1], m)  # I[k] for hitting k
    # With mode="drop" and default target value m, args[1:] elements with hit=False are ignored
    indices = indices.at[target].set(args[1:] - m, mode="drop")
    return indices


@jax.jit(static_argnames=["states_size", "return_indices"])
def uniquify_states(
    states_p: PackedStateList, states_size: int | None = None, return_indices: bool = False
) -> StateList:
    """A stripped-down implementation of jnp.unique.

    The returned array will have shape (states_size, states_p.shape[1]). If states_size is greater
    than the number of unique states, the residual entries at the end are filled with 255.

    If ``states_p`` is sharded along axis 0 (and ``return_indices`` is False), the states are
    uniquified shard by shard without ever gathering the full array on one device (see
    `_uniquify_states_sharded`). The output is then sharded as well, but it is *not* globally
    sorted, and the fill-in entries are not all at the end of the array: each shard of the output
    is sorted and padded with 255 at its own end. In this case ``states_size`` must be divisible by
    the number of shards.
    """
    if states_size is None:
        states_size = states_p.shape[0]

    # TODO: It should be possible to return indices even when the input is sharded
    if not return_indices and not (mesh := get_abstract_mesh()).empty:
        logdebug("Calling _uniquify_states_sharded from uniquify_states")
        spec = jax.typeof(states_p).sharding.spec
        if len(spec) > 0 and spec[0] is not None:
            uniquified = _uniquify_states_sharded(states_p, states_size, spec[0])
            return jax.reshard(uniquified, P(mesh.axis_names, None))
    return _uniquify_states_local(states_p, states_size, return_indices)


def _uniquify_states_local(
    states_p: PackedStateList, states_size: int, return_indices: bool = False
) -> StateList:
    """Single-array implementation of uniquify_states: sorted output, fill-in at the end."""
    # Perform a lexsort
    iota = jax.lax.broadcasted_iota(np.int32, (states_p.shape[0],), 0)
    perm = jax.lax.sort((*states_p.T, iota), dimension=0, num_keys=states_p.shape[1])[-1]
    states_srt = states_p[perm]
    # Uniqueness flag for elements 1 to N-1
    is_unique = jnp.any(jax.lax.ne(states_srt[1:], states_srt[:-1]), axis=1)
    # Element 0 is always considered unique -> add 1
    total_unique = jnp.sum(is_unique, dtype=np.int32) + 1
    # This cumsum(bincount(cumsum)) accounts for the uniqueness of the 0th element
    idx_unique = jnp.cumsum(
        jnp.bincount(jnp.cumsum(is_unique, dtype=np.int32), length=states_size), dtype=np.int32
    )
    # Finally flag out filler slots by setting total_unique: to -1
    if states_size != states_p.shape[0]:
        iota = jax.lax.broadcasted_iota(np.int32, (states_size,), 0)
    idx_unique = jnp.where(iota < total_unique, idx_unique, -1)
    # With wrap_negative_indices=False we'll have 255 for filler slots
    uniquified = states_srt.at[idx_unique].get(
        mode="fill", fill_value=255, wrap_negative_indices=False
    )
    if return_indices:
        return uniquified, perm.at[idx_unique].get(
            mode="fill", fill_value=-1, wrap_negative_indices=False
        )
    return uniquified


def _uniquify_states_sharded(
    states_p: PackedStateList, states_size: int, axes: str | tuple[str, ...]
) -> StateList:
    """Sharded version of uniquify_states.

    `states_p` is split along axis 0 into `n` shards. The steps are:

    1. Each device uniquifies its own shard independently, producing `states_size // n` sorted rows
       with 255-filled rows at the end.
    2. The (step 1) shards are passed around the ring of devices with `ppermute`, so that at step
       `t = 1, ..., n // 2` device `i` holds shard `j = (i + t) % n`. Device `i` finds the rows
       that its local shard and shard `j` have in common using the same concatenate-and-stable-sort
       trick as in `get_xsource`: with the rows of `j` placed first, `T[k] == T[k+1]` with `I[k]`
       in `j` and `I[k+1]` in the local shard flags row `I[k+1] - m` of the local shard and row
       `I[k]` of shard `j` as duplicates of each other. Of the two copies, the one in the shard with
       the lower index is to be removed.
    3. Because the unordered pair of shards `{i, j}` is visited from `i` when `j = i + t` for some
       `t < n / 2` (and, for even `n`, from the lower-indexed device when `t = n / 2`), every pair
       is compared exactly once and each device sorts only about `n / 2` times. If the copy to be
       removed is in the local shard, the flag is recorded locally. Otherwise it is recorded in a
       flag array that travels with the remote shard; after the last step the flag arrays are
       sent back to the devices that own the shards with one more `ppermute`.
    4. The flagged rows are removed and the remaining rows are moved to the front of the shard,
       preserving their order.

    A state present in the shards `i_1 < i_2 < ... < i_k` is removed from all but `i_k`, since in
    every comparison the copy in the lower-indexed shard is flagged and the flags depend only on
    the shards from step 1. Each device sorts arrays of `2m` rows (`m = states_size // n`) rather
    than the full array, which also removes the limit on the array size imposed by `lax.sort`.
    """
    axes = (axes,) if isinstance(axes, str) else tuple(axes)
    mesh = get_abstract_mesh()
    nshards = int(np.prod([mesh.shape[axis] for axis in axes]))
    if states_size % nshards != 0:
        raise ValueError(f"states_size ({states_size}) must be divisible by {nshards}")
    m = states_size // nshards
    nsteps = nshards // 2
    # Device i receives from device i + 1, so after t steps device i holds shard (i + t) % n
    perm_next = [(i, (i - 1) % nshards) for i in range(nshards)]
    # Send back to the owner after nsteps steps
    perm_home = [(i, (i + nsteps) % nshards) for i in range(nshards)]

    @jax.shard_map(in_specs=P(axes, None), out_specs=P(axes, None))
    def _local(block):
        local = _uniquify_states_local(block, m)
        if nshards == 1:
            return local

        nbytes = local.shape[1]
        my_idx = jax.lax.axis_index(axes)
        iota = jax.lax.iota(np.int32, 2 * m)

        def flag_duplicates(t, remote, dup, rdup):
            joined = jnp.concatenate([remote, local], axis=0)
            *keys, idx = jax.lax.sort(tuple(joined.T) + (iota,), num_keys=nbytes)
            keys = jnp.stack(keys, axis=1)  # T
            hit = (
                jnp.all(jnp.equal(keys[:-1], keys[1:]), axis=1)  # T[k] == T[k+1]
                & (idx[:-1] < m)  # I[k] is in remote
                & (idx[1:] >= m)  # I[k+1] is in local
            )
            # The copy in the shard with the lower index is removed. The remote shard has the higher
            # index unless the ring wrapped around.
            remote_higher = my_idx + t < nshards
            local_target = jnp.where(hit & remote_higher, idx[1:] - m, m)  # m -> dropped
            remote_target = jnp.where(hit & ~remote_higher, idx[:-1], m)
            dup = dup.at[local_target].set(True, mode="drop")
            rdup = rdup.at[remote_target].set(True, mode="drop")
            return dup, rdup

        def check(t, remote, dup, rdup):
            # Each pair of shards must be compared once. At t = n / 2 (even n), device i and device
            # i + n / 2 hold each other's shards; the lower-indexed one does the work.
            active = (2 * t < nshards) | (my_idx + t < nshards)
            return jax.lax.cond(
                active, flag_duplicates, lambda t, r, d, rd: (d, rd), t, remote, dup, rdup
            )

        def step(t, carry):
            remote, dup, rdup = carry
            # Issue the transfer first so that it can overlap with the sort
            next_remote = jax.lax.ppermute(remote, axes, perm_next)
            dup, rdup = check(t, remote, dup, rdup)
            # The flags of the remote shard travel with it
            return next_remote, dup, jax.lax.ppermute(rdup, axes, perm_next)

        # Initialize from local so that the carries are device-varying
        dup = jnp.zeros_like(local[:, 0], dtype=bool)
        remote = jax.lax.ppermute(local, axes, perm_next)  # shard (my_idx + 1) % n
        remote, dup, rdup = jax.lax.fori_loop(1, nsteps, step, (remote, dup, jnp.zeros_like(dup)))
        dup, rdup = check(nsteps, remote, dup, rdup)
        # rdup now belongs to shard (my_idx + nsteps) % n
        dup |= jax.lax.ppermute(rdup, axes, perm_home)

        # Move the surviving rows to the front
        keep = jnp.logical_not(dup) & (local[:, 0] >> 7 == 0)
        position = jnp.where(keep, jnp.cumsum(keep, dtype=np.int32) - 1, m)
        return jnp.full_like(local, 255).at[position].set(local, mode="drop")

    return _local(states_p)


@jax.jit(static_argnames=["unique_input", "bundle"])
def get_xsource(
    xsignature: NDArray[np.uint8],
    states_p: PackedStateList,
    unique_input: bool = True,
    bundle: int = 1,
) -> jax.Array:
    """Return an index array into the source of an X operation.

    Let `V` be a vector of complex or float values with shape `[N]`, `S` be a unique 2-d array
    of uint8 with shape `[N, B]` where `B = ceil(Q/8)`, and `X` be a vector of uint8 with shape
    `[B]`. An unpacked (truncated to `Q` bits) `X` is a bitstring that represents the location of X
    being applied to the states in `S`; X (I) is applied to qubit `q` if `Q-q-1`th bit is 1 (0). Let
    `P` be the projector of the shape `[2 ** Q]` state vector `W` onto `V`.

    We want to find a vector of indices `A` where `(PXW)[i] = V[A[i]]`. This is trivial if `P` is
    the identity (or equivalently if `S` contains all bitstrings from `0` to `2^Q-1`), because then
    we know that `S[i] = i` and therefore `A[i] = i ^ X`. In the presence of a nontrivial
    projection, we must take care of not only the source location but also the existence of the
    source itself, since it is not guaranteed that `S[i] ^ X` is in `S`. When it is not, we set
    `A[i] = -1` so that `V[A[i]]` can default to a `fill_value` of 0.0 through `at[].get()` applied
    to `V`.

    To find `A`, we first concatenate `S` and `S ^ X` into a `[2N, B]` array and perform a stable
    sort along axis 0 to obtain an array `T`. Indices from `0` to `2N` are sorted together so that
    the resulting index array `I` has value `i` at index `k` such that `T[k] = S[i]` (`i < N`) or
    `T[k] = (S^X)[i-N]` (`i >= N`). Then, if `T[k] == T[k+1]`, `A[I[k]] = I[k+1] - N`. On the other
    hand, `T[k] != T[k+1]` where `I[k] < N` implies that the source bitstring does not exist for
    `S[I[k]]` and therefore `A[I[k]]` must be set to `-1`.

    If `sorted_input` is True and `states_p` is sharded along axis 0, the matching is done shard by
    shard without ever gathering `S` on a single device (see `_get_xsource_sharded`). In this case
    `bundle` is the number of remote shards to be compared with the local shard at once; it must
    divide the number of shards and is ignored otherwise.
    """
    if not unique_input:
        states_p = uniquify_states(states_p)

    if (axes := _states_sharding_axes(states_p)) is not None:
        logdebug("Calling _get_xsources_sharded from get_xsource with bundle factor %d", bundle)
        return _get_xsources_sharded(xsignature[None], states_p, axes, bundle)[0]

    mapped_states = jnp.bitwise_xor(states_p, xsignature)  # S^X
    xsource = match_indices(
        states_p,
        mapped_states,
        is_valid=lambda s: s[:, 0] >> 7 == 0
    )
    return xsource


def _states_sharding_axes(states_p: PackedStateList) -> str | tuple[str, ...] | None:
    """Return the mesh axes along which axis 0 of states_p is sharded, or None."""
    if get_abstract_mesh().empty:
        return None
    spec = jax.typeof(states_p).sharding.spec
    if len(spec) > 0 and spec[0] is not None:
        return spec[0]
    return None


@jax.jit(static_argnames=["sorted_input", "bundle"])
def get_xsources(
    xsignatures: NDArray[np.uint8],
    states_p: PackedStateList,
    sorted_input: bool = True,
    bundle: int = 1,
) -> jax.Array:
    """Return the stacked outputs of `get_xsource` for all rows of `xsignatures`.

    The result has shape `[K, N]` for `xsignatures` of shape `[K, B]`. If `sorted_input` is True
    and `states_p` is sharded along axis 0, the data transfers between devices are shared among all
    `K` signatures: each remote shard (or bundle of shards, see `bundle`) is transferred once and
    then compared with the local shard for all signatures in turn, instead of the whole ring of
    transfers being repeated `K` times (see `_get_xsources_sharded`). Otherwise this is a loop
    over `get_xsource`.
    """
    if sorted_input and (axes := _states_sharding_axes(states_p)) is not None:
        logdebug("Calling _get_xsources_sharded from get_xsources with bundle factor %d", bundle)
        xsources = _get_xsources_sharded(xsignatures, states_p, axes, bundle)
        return jax.reshard(xsources, P(None, get_abstract_mesh().axis_names))

    return jax.lax.scan(
        lambda _, x: (None, get_xsource(x, states_p, sorted_input, bundle)), None, xsignatures
    )[1]


def _get_xsources_sharded(
    xsignatures: NDArray[np.uint8],
    states_p: PackedStateList,
    axes: str | tuple[str, ...],
    bundle: int = 1,
) -> jax.Array:
    """Sharded version of get_xsource for unique input and multiple X signatures.

    `states_p` is split along axis 0 into `n` contiguous shards of `m` rows each. The rows must be
    unique (except for filler rows), but their order within and across shards does not matter. Each
    device visits all `n` shards of `S` (its own first, then the others, brought in with
    `ppermute`) in `n / c` steps, where `c` is `bundle`. In each step `c` shards `R_1, ..., R_c`
    are transferred once, and then, for each of the `K` rows `X` of `xsignatures` in turn, they are
    concatenated (in this order) with `S_loc ^ X` and the result is sorted with the same
    stable-sort trick used in the unsharded case. Because `S` is unique and `x -> x ^ X` is a
    bijection, each key occurs at most once among the `R`s and once in `S_loc ^ X`, and a hit at
    sorted position `k` (`T[k] == T[k+1]`, `I[k] < cm <= I[k+1]`) means that `A[I[k+1] - cm]` is the
    global index of row `I[k]` of the concatenated `R`s.

    Each device sorts `K n / c` arrays of length `(c + 1)m` instead of `K` arrays of length `2nm`,
    and the number of `ppermute` calls is independent of `K`. Larger `c` is faster as long as
    sorting time is nearly linear in the array length, but requires `c` times more memory and a
    sort of `(c + 1)m` rows must be supported by the backend. Filler rows (first byte >= 128, see
    `uniquify_states`) always get -1. The result has shape `[K, N]`, is sharded along `axes` in
    axis 1, and holds int32 (int64 if n m > 2**31) indices.
    """
    axes = (axes,) if isinstance(axes, str) else tuple(axes)
    mesh = get_abstract_mesh()
    nshards = int(np.prod([mesh.shape[axis] for axis in axes]))
    if bundle == 0:
        bundle = nshards
    if bundle < 1 or nshards % bundle != 0:
        raise ValueError(f"bundle ({bundle}) must be a positive divisor of the number of shards")
    nsteps = nshards // bundle
    index_dtype = np.int32 if states_p.shape[0] <= 2**31 else np.int64
    invalid = index_dtype(-1)
    logdebug("Index dtype is %s for states_p size of %d", str(index_dtype), states_p.shape[0])

    def shift(shards, distance):
        # Device i receives from device i + distance
        perm = [(i, (i - distance) % nshards) for i in range(nshards)]
        return jax.lax.ppermute(shards, axes, perm)

    @jax.shard_map(in_specs=(P(), P(axes, None)), out_specs=P(None, axes))
    def _local(xsigs, local):
        m, nbytes = local.shape
        nsigs = xsigs.shape[0]
        nremote = bundle * m
        my_idx = jax.lax.axis_index(axes)
        iota = jax.lax.iota(np.int32, nremote + m)

        def match(remotes, istep, xsig, out):
            mapped = jnp.bitwise_xor(local, xsig)  # S_loc ^ X
            joined = jnp.concatenate([remotes.reshape(nremote, nbytes), mapped], axis=0)
            *keys, idx = jax.lax.sort(tuple(joined.T) + (iota,), num_keys=nbytes)
            idx = idx.astype(index_dtype)
            keys = jnp.stack(keys, axis=1)  # T
            hit = (
                jnp.all(jnp.equal(keys[:-1], keys[1:]), axis=1)  # T[k] == T[k+1]
                & (idx[:-1] < nremote)  # I[k] is in remotes
                & (idx[1:] >= nremote)  # I[k+1] is in mapped
            )
            target = jnp.where(hit, idx[1:] - nremote, m)  # m is out of bounds -> dropped
            # Row idx[:-1] % m of the (idx[:-1] // m)th remote shard of this step
            shard_idx = (my_idx + istep * bundle + idx[:-1] // m) % nshards
            return out.at[target].set(shard_idx * m + idx[:-1] % m, mode="drop")

        def match_all(remotes, istep, out):
            def one(k, out):
                return out.at[k].set(match(remotes, istep, xsigs[k], out[k]))

            return jax.lax.fori_loop(0, nsigs, one, out)

        def step(istep, carry):
            remotes, out = carry
            # Issue the transfer first so that it can overlap with the sorts
            next_remotes = shift(remotes, bundle)
            return next_remotes, match_all(remotes, istep, out)

        # In step i, remote shard j holds shard (my_idx + i * c + j) % n
        remotes = jnp.stack([local] + [shift(local, j) for j in range(1, bundle)])
        # Initialize from local so that the carry is device-varying
        out = jnp.broadcast_to(jnp.full_like(local[:, 0], invalid, dtype=index_dtype), (nsigs, m))
        if nsteps > 1:
            remotes, out = jax.lax.fori_loop(0, nsteps - 1, step, (remotes, out))
        out = match_all(remotes, nsteps - 1, out)
        return jnp.where(local[:, 0] >> 7 == 1, invalid, out)

    return _local(jnp.asarray(xsignatures), states_p)


@jax.jit
def get_diag_signs(zsignatures: NDArray[np.uint8], states: StateList) -> jax.Array:
    """Return the packed sign bits."""
    out_sharding = jax.typeof(states).sharding

    def get_signs(carry, zsignature):
        out, ibyte, ibit = carry
        sign_bits = jnp.sum(jnp.bitwise_count(states & zsignature), axis=1, dtype=np.uint8) & 1
        # bits and bytes are counted from the left
        out = out.at[:, ibyte].add(sign_bits << (7 - ibit), out_sharding=out_sharding)
        ibyte, ibit = jax.lax.cond(ibit == 7, lambda: (ibyte + 1, 0), lambda: (ibyte, ibit + 1))
        return (out, ibyte, ibit), None

    num_bytes = np.ceil(zsignatures.shape[0] / 8).astype(int)
    init = jnp.zeros((states.shape[0], num_bytes), dtype=np.uint8, out_sharding=out_sharding)
    return jax.lax.scan(get_signs, (init, 0, 0), zsignatures)[0][0]


@jax.jit
def compute_diagonal(diag_signs: NDArray[np.uint8], coeffs: NDArray[np.inexact]) -> jax.Array:
    """Compute the diagonals from the sign bits and coefficients."""

    def cond_fn(val):
        iterm = val[1]
        return jnp.logical_and(iterm < coeffs.shape[0], jnp.not_equal(coeffs[iterm], 0.0))

    def add_diag(val):
        diagonal, iterm = val
        coeff = coeffs[iterm]
        ibyte = iterm // 8
        ibit = iterm & 255
        signed = (diag_signs[:, ibyte] >> (7 - ibit)) & 1
        signs = 1.0 - 2.0 * signed
        return diagonal + coeff * signs, iterm + 1

    signs_sharding = jax.typeof(diag_signs).sharding
    out_sharding = NamedSharding(signs_sharding.mesh, P(signs_sharding.spec[0]))
    init = jnp.zeros(diag_signs.shape[0], dtype=coeffs.dtype, out_sharding=out_sharding)
    if varying_axes := jax.typeof(diag_signs).manual_axis_type.varying:
        init = jax.lax.pcast(init, tuple(varying_axes), to="varying")
    return jax.lax.while_loop(cond_fn, add_diag, (init, 0))[0]


@jax.jit
def get_diagonal(
    zsignatures: NDArray[np.uint8], coeffs: NDArray[np.inexact], states: StateList
) -> jax.Array:
    """Return the fully composed diagonals for one X signature."""

    # Null terms are removed with hamiltonian.simplify() so we iterate until we hit coeff=0
    def cond_fn(val):
        iterm = val[1]
        return jnp.logical_and(iterm < coeffs.shape[0], jnp.not_equal(coeffs[iterm], 0.0))

    def add_diag(val):
        diagonal, iterm = val
        zsignature = zsignatures[iterm]
        coeff = coeffs[iterm]
        signed = jnp.sum(jnp.bitwise_count(states & zsignature), axis=1, dtype=np.uint8) & 1
        signs = 1.0 - 2.0 * signed
        return diagonal + coeff * signs, iterm + 1

    states_sharding = jax.typeof(states).sharding
    out_sharding = NamedSharding(states_sharding.mesh, P(states_sharding.spec[0]))
    init = jnp.zeros(states.shape[0], dtype=coeffs.dtype, out_sharding=out_sharding)
    if varying_axes := jax.typeof(states).manual_axis_type.varying:
        init = jax.lax.pcast(init, tuple(varying_axes), to="varying")
    return jax.lax.while_loop(cond_fn, add_diag, (init, 0))[0]


@jax.jit
def apply_xgrp(
    xsource: NDArray[np.integer], diagonal: NDArray[np.inexact], vec: NDArray[np.inexact]
) -> jax.Array:
    """Gather vector entries from the source indices and multiply them with diagonals."""
    xvec = vec.at[xsource].get(
        mode="fill",
        fill_value=0.0,
        wrap_negative_indices=False,
        out_sharding=jax.typeof(xsource).sharding,
    )
    return xvec * diagonal


@jax.jit(static_argnames=["bundle"])
def apply_h(
    vec: NDArray[np.inexact],
    xsignatures: NDArray[np.uint8],
    zsignatures: NDArray[np.uint8],
    coeffs: NDArray[np.inexact],
    states: StateList,
    bundle: int = 1,
) -> jax.Array:
    """Return Hv using X and Z signatures and Pauli coefficients."""

    def fn(out, val):
        xsig, zsigs, cs = val
        xsource = get_xsource(xsig, states, bundle=bundle)
        diagonal = get_diagonal(zsigs, cs, states)
        return out + apply_xgrp(xsource, diagonal, vec), None

    return jax.lax.scan(fn, jnp.zeros_like(vec), (xsignatures, zsignatures, coeffs))[0]


@jax.jit(static_argnames=["bundle"])
def apply_h_s_cached(
    vec: NDArray[np.inexact],
    xsignatures: NDArray[np.uint8],
    states: StateList,
    diag_signs: NDArray[np.uint8],
    coeffs: NDArray[np.inexact],
    bundle: int = 1,
) -> jax.Array:
    """Return Hv using X signatures, precomputed Z signs, and Pauli coefficients."""

    def fn(out, val):
        xsig, signs, cs = val
        xsource = get_xsource(xsig, states, bundle=bundle)
        diagonal = compute_diagonal(signs, cs)
        return out + apply_xgrp(xsource, diagonal, vec), None

    return jax.lax.scan(fn, jnp.zeros_like(vec), (xsignatures, diag_signs, coeffs))[0]


@jax.jit(static_argnames=["bundle"])
def apply_h_z_cached(
    vec: NDArray[np.inexact],
    xsignatures: NDArray[np.uint8],
    states: StateList,
    diagonals: NDArray[np.inexact],
    bundle: int = 1,
) -> jax.Array:
    """Return Hv using X signatures and precomputed diagonals data."""

    def fn(out, val):
        xsource = get_xsource(val[0], states, bundle=bundle)
        return out + apply_xgrp(xsource, val[1], vec), None

    return jax.lax.scan(fn, jnp.zeros_like(vec), (xsignatures, diagonals))[0]


@jax.jit
def apply_h_x_cached(
    vec_block: NDArray[np.inexact],
    xsources_block: NDArray[np.integer],
    zsignatures: NDArray[np.uint8],
    coeffs: NDArray[np.inexact],
    states_block: StateList,
    out_block: NDArray[np.inexact],
    offset: int,
) -> jax.Array:
    """Return Hv using precomputed xsources, Z signatures, and Pauli coefficients."""

    def fn(out, val):
        xsource, zsigs, cs = val
        diagonal = get_diagonal(zsigs, cs, states_block)
        return out + apply_xgrp(xsource - offset, diagonal, vec_block), None

    return jax.lax.scan(fn, out_block, (xsources_block, zsignatures, coeffs))[0]


@jax.jit
def apply_h_xs_cached(
    vec: NDArray[np.inexact],
    xsources: NDArray[np.integer],
    diag_signs: NDArray[np.uint8],
    coeffs: NDArray[np.inexact],
    out_block: NDArray[np.inexact],
    offset: int,
) -> jax.Array:
    """Return Hv using precomputed xsources and diagonals data."""

    def fn(out, val):
        xsource, dsigns, cs = val
        diagonal = compute_diagonal(dsigns, cs)
        return out + apply_xgrp(xsource - offset, diagonal, vec), None

    return jax.lax.scan(fn, out_block, (xsources, diag_signs, coeffs))[0]


@jax.jit
def apply_h_xz_cached(
    vec: NDArray[np.inexact],
    xsources: NDArray[np.integer],
    diagonals: NDArray[np.inexact],
    out_block: NDArray[np.inexact],
    offset: int,
) -> jax.Array:
    """Return Hv using precomputed xsources and diagonals data."""
    return jax.lax.scan(
        lambda out, val: (out + apply_xgrp(val[0] - offset, val[1], vec), None),
        out_block,
        (xsources, diagonals),
    )[0]


def make_x_cached_matvec(matvec: Callable, in_specs: tuple[P, ...], bundle: int = 1):
    if (mesh := get_abstract_mesh()).size <= 1:
        @jax.jit
        def _matvec(vec, *_args):
            _args += (jnp.zeros_like(vec), 0)
            return matvec(vec, *_args)

    elif bundle == 0:
        @jax.jit
        @jax.shard_map(in_specs=(P(mesh.axis_names),) + in_specs, out_specs=P(mesh.axis_names))
        def _matvec(vec_shard, *_args):
            in_vec = jax.lax.all_gather(vec_shard, mesh.axis_names, tiled=True)
            _args += (jnp.zeros_like(vec_shard), 0)
            return matvec(in_vec, *_args)

    elif bundle < 0 or mesh.size % bundle != 0:
        raise ValueError("bundle must be positive and divide the mesh size evenly")

    else:
        @jax.jit
        @jax.shard_map(in_specs=(P(mesh.axis_names),) + in_specs, out_specs=P(mesh.axis_names))
        def _matvec(vec_shard, *_args):
            my_idx = jax.lax.axis_index(mesh.axis_names)
            shard_size = vec_shard.shape[0]

            def from_block(block_idx, out_shard):
                def make_in_vec(ishard):
                    shard_idx = bundle * block_idx + ishard
                    return jax.lax.psum(vec_shard * (shard_idx == my_idx), mesh.axis_names)

                in_vec = jax.lax.map(make_in_vec, jnp.arange(bundle)).reshape(-1)
                offset = shard_size * bundle * block_idx
                args_block = _args + (out_shard, offset)
                return matvec(in_vec, *args_block)

            return jax.lax.fori_loop(0, mesh.size // bundle, from_block, jnp.zeros_like(vec_shard))

    return _matvec


LOG = logging.getLogger(__name__)

def loginfo(msg, *args):
    if jax.process_index() == 0:
        LOG.info(msg, *args)

def logdebug(msg, *args):
    if jax.process_index() == 0:
        LOG.debug(msg, *args)
