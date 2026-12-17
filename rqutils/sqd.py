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

- Extracting the set :math:`B = \{\mathbf{b}_n\}_{n=1}^N` of unique bitstrings from the input list.
- Computing (on the fly) the matrix elements :math:`\langle \mathbf{b}_m | P_k | \mathbf{b}_n \rangle`
  for all :math:`m, n` for each Pauli string :math:`P_k` of the Hamiltonian.
- Solving the eigenvalue problem.

The last point is taken care of by the `ground_locg` solver provided in this package, which takes a
linear map (matrix-vector multiplication) function and an initial-guess vector as inputs. The
central tasks here are thus the uniquification and the definition of the linear map function.
Details are discussed in the following sections.

A usage example of this module can be found at
`examples/sqd.py <https://github.com/UTokyo-ICEPP/rqutils/tree/main/examples/sqd.py>`__.

Linear map algorithm
====================

The linear map algorithm takes advantage of the symplectic representation of Pauli strings. The
:math:`k`-th term in the Hamiltonian is a product of a real coefficient :math:`c_k` and a Pauli
string :math:`P_k`. In the symplectic representation,

.. math::

    c_k P_k = c_k (-i)^{\mathbf{x}_k \cdot \mathbf{z}_k}
                \bigotimes_{j=0}^{q-1} Z^{z_{k,j}} X^{x_{k,j}}

where :math:`\mathbf{x}_k` (X signature) and :math:`\mathbf{z}_k` (Z signature) are binary vectors
of length :math:`q` (number of qubits). The X and Z signatures are bit-packed into arrays of 8-bit
integers with a left padding 0 bit.

In the preparation stage of the algorithm, the terms of the input Hamiltonian are grouped by the X
signature (for example, XIZ and YZI will belong to the same group). For each X signature, there will
be multiple Z signatures and the corresponding phased coefficients
:math:`\tilde{c}_k := c_k (-i)^{\mathbf{x}_k \cdot \mathbf{z}_k}`.

Let :math:`L` be the number of distinct X signatures in the Hamiltonian, and :math:`G_{\ell}` be the
indices of Hamiltonian terms with the :math:`\ell`-th X signature. The
matrix-vector operation to be passed to the solver acts on the length-:math:`N` vector :math:`\alpha`
of amplitudes as

.. math::

    \beta_n = \sum_{\ell=1}^{L} \left( \sum_{k \in G_{\ell}} \tilde{c}_k
                                    (-1)^{\mathbf{b}_n \cdot \mathbf{z}_k} \right)
                                \alpha_{\bar{\sigma}(\ell, n)}.

The index :math:`\bar{\sigma}(\ell, n)` (X source index) is defined by

.. math::

    \mathbf{b}_n = \bar{\mathbf{x}}_{\ell} \oplus \mathbf{b}_{\bar{\sigma}(\ell, n)},

where :math:`\mathbf{x}}_{\ell}` is the X signature of the :math:`\ell`-th group. If there is no
bitstring in :math:`B` that satisfy the equation, :math:`\bar{\sigma}(\ell, n)` is set to an invalid
index value (-1).

Caching
-------

In the expressions above, X source indices :math:`\bar{\sigma}(\ell, n)` and the diagonal factors
:math:`(-1)^{\mathbf{b}_n \cdot \mathbf{z}_k}` do not depend on the coefficient vector
:math:`\alpha` and can be determined once :math:`B` is given. In fact, the composition of the sign
factors with the Pauli coefficients

.. math::

    \kappa_{\ell, m} = \sum_{k \in G_{\ell}} \tilde{c}_k (-1)^{\mathbf{b}_n \cdot \mathbf{z}_k}

is entirely static in the same way. It is therefore possible to consider caching these vectors and
reusing them in the repeated call to the matrix-vector function. There is however a tradeoff between
the compute time and memory footprint, as is always the case with caching.

Concretely, caching the X source indices requires :math:`4LN` or :math:`8LN` bytes of memory,
depending on :math:`N` (If :math:`N < 2^{31}` we use 32-bit integers to index, while larger
:math:`N` requires 64 bits). Caching the sign bits will require :math:`\lceil \frac{K}{8} \rceil N`
bytes, where :math:`K` is the number of distinct Paulis in the Hamiltonian. This "dense" packing
however may cause inefficiencies in computation that defeats the purpose of caching. If the entire
:math:`\kappa_{\ell, m}` coefficients are cached instead of the sign bits, :math:`8 L N` or
:math:`16 L N` bytes are used, depending on whether the vector is real or complex (i.e., if there
are terms in the Hamiltonian with odd numbers of Ys).

Given that identifying the X source indices is an expensive operation, while the other diagonal
operations are not, the default behavior of this function is to cache only the source indices.
Note however that there are cases when further caching can actually be advantageous also in terms of
memory. This is because :math:`B` will not be used after caching both the source indices and sign
bits / coefficient sums. Since :math:`B` occupies :math:`\left\lceil q/8 \right\rceil N` bytes of
memory, caching setting should be adjusted according to the values of :math:`q` and
:math:`K` or :math:`L`.

Distributed arrays
==================

When the SQD function is called within a context where the global mesh is set via
``jax.set_mesh(mesh)``, the list of bitstrings :math:`B` and the state vector :math:`\alpha` are
distributed (sharded) among the devices in the mesh, and accordingly all arrays with an axis with
size :math:`N` follow the same sharding. Even the most aggressive caching strategy described above
will be possible this way.

Several internal functions take fundamentally different paths when the inputs are sharded. At the
user level, the difference between sharded and non-sharded paths appear in the order of the subspace
dimensions in the output.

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
       Ignored on a single device. If set to 0, all shards are staged via all_gather."""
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

    The :math:`q`-qubit Hamiltonian can be given in three different forms:

    * A tuple of two lists, where the first list enumerates the Pauli strings :math:`Q` as strs and
      the second contains the coefficients :math:`\alpha`.
    * Qiskit SparsePauliOp
    * PauliSumXZ (From :mod:`rqutils.paulis.symplectic`)

    States must have binary values and can be passed as an array of integers or booleans.

    Internally, the states are bit-packed and represented by :math:`\lceil (q+1)/8 \rceil`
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
        If both return_eigvec and return_niter are False in the options, the calculated ground state
        energy is returned. Otherwise a tuple is returned with the energy at the first element,
        followed by the ground state vector and sorted uniquified states if return_eigvec is True,
        and by the number of required LOCG iterations if return_niter is True.
    """
    if isinstance(options, dict):
        options = SQDOptions(**options)

    if states_size is None:
        states_size = states.shape[0]
    if states_size < states.shape[0]:
        raise ValueError("states_size smaller than the states array length")
    if not (mesh := get_abstract_mesh()).empty and (resid := states_size % mesh.size) != 0:
        logdebug("Adjusting states_size to make the array divisible by %d", mesh.size)
        states_size += mesh.size - resid

    if not isinstance(hamiltonian, PauliSumXZ):
        hamiltonian = PauliSumXZ.from_paulisum(hamiltonian, force_real=True, add_padding=True)

    # Need an extra left zero bit to distinguish fill-in states from the inputs after
    # unique(..., size=X, fill_value=255)
    # We need to insert the bit with pad() at this point because packbits() fills from the left
    # Perhaps write a new ufunc if this becomes too slow for very large input?
    states_p = np.packbits(np.pad(states.astype(np.uint8), {1: (1, 0)}), axis=1)
    if (pad_size := states_size > states_p.shape[0]) > 0:
        states_p = np.pad(states_p, {0: (0, pad_size)}, constant_values=255)

    logdebug("Starting SQD with array size %s", states_size)
    start = time.time()
    result = run_sqd(hamiltonian, states_p, options)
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
    raise NotImplementedError("Currently under maintenance")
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


@jax.jit(static_argnames=["options", "log_level"])
def run_sqd(
    hamiltonian: PauliSumXZ,
    states_p: PackedStateList,
    options: SQDOptions | None = None,
    log_level: int = logging.INFO,
) -> tuple[float] | tuple[float, jax.Array, jax.Array, int]:
    """JIT-compiled part of the SQD function."""
    mesh = get_abstract_mesh()
    axis_names = mesh.axis_names
    states_size = states_p.shape[0]

    if options is None:
        options = SQDOptions()

    if (options.cache_strategy[0] > 0
            and mesh.size > 1
            and states_size % mesh.size == 0
            and _states_sharding_axes(states_p) is None):
        logdebug("Resharding states_p over axes %s", axis_names)
        states_p = jax.reshard(states_p, P(axis_names, None))

    logdebug("Uniquifying states (size %s)", states_size)
    states_u = uniquify_states(states_p)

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
    is_valid: Callable | None = None,
    not_found: int | None = None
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
    n = haystack.shape[0]
    if not_found is None:
        not_found = n
    iota = jax.lax.iota(np.int32, m + n)
    args = jax.lax.sort(
        tuple(jnp.concatenate([x, y]) for x, y in zip(needles.T, haystack.T)) + (iota,),
        num_keys=num_keys
    )[-1]  # I
    sorted = jnp.concatenate([needles, haystack], axis=0)[args]  # P
    hit = jnp.all(jnp.equal(sorted[:-1], sorted[1:]), axis=1)  # P[k] == P[k+1]
    if is_valid is not None:
        hit &= is_valid(sorted[:-1])
    # Use full_like to inherit sharding spec etc.
    indices = jnp.full_like(needles[:, 0], not_found, dtype=np.int32)
    target = jnp.where(hit, args[:-1], m)  # I[k] for hitting k. Slots with target=m are ignored
    indices = indices.at[target].set(args[1:] - m)
    return indices


@jax.jit
def uniquify_states(states_p: PackedStateList) -> PackedStateList:
    """Return a valid-unique list of states.

    The returned array will have the same shape as the input, and contains exactly one copy of all
    distinct state bitstrings and as many copies of invalid (all 1) bitstrings as necessary.
    """
    if (axes := _states_sharding_axes(states_p)) is not None:
        logdebug("Calling _uniquify_states_sharded from uniquify_states")
        return _uniquify_states_sharded(states_p, axes)

    return _uniquify_states_local(states_p)


def _uniquify_states_local(states_p: PackedStateList) -> PackedStateList:
    """Single-array implementation of uniquify_states."""
    m, num_keys = states_p.shape
    # Perform a lexsort
    iota = jax.lax.broadcasted_iota(np.int32, (m,), 0)
    perm = jax.lax.sort((*states_p.T, iota), dimension=0, num_keys=num_keys)[-1]
    states_srt = states_p[perm]
    # Uniqueness flag for elements 1 to N-1
    is_unique = jnp.any(jax.lax.ne(states_srt[1:], states_srt[:-1]), axis=1)
    idx_dup = jnp.where(is_unique, m, iota[1:])
    return states_srt.at[idx_dup].set(255)


def _uniquify_states_sharded(
    states_p: PackedStateList, axes: str | tuple[str, ...]
) -> PackedStateList:
    """Sharded version of uniquify_states.

    `states_p` is split along axis 0 into `n` shards. The steps are:

    1. Each device uniquifies its own shard independently, producing valid-unique arrays of length
       `m = states_size // n`.
    2. The (step 1) shards are passed around the ring of devices with `ppermute`, so that at step
       `t = 1, ..., n // 2` device `i` holds shard `j = (i + t) % n`. Device `i` finds the rows
       that its local shard and shard `j` have in common using `match_indices`. The function returns
       an array of indices `I` into the remote shard identifying common entries between the two
       shards. Index `I[p]` is the location in the remote shard of the entry identical to the `p` th
       entry of the local shard, and is -1 if such an entry is not found. Therefore, if `I[p] >= 0`,
       `p` th row of the local shard and `I[p]` th row of the remote shard are duplicates. Of the
       two copies, the one in the shard with the lower index is to be removed.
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
    the shards from step 1. Each device sorts arrays of `2m` rows rather than the full array, which
    also removes the limit on the array size imposed by `lax.sort`.
    """
    states_size = states_p.shape[0]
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
        local = _uniquify_states_local(block)
        if nshards == 1:
            return local

        my_idx = jax.lax.axis_index(axes)

        def flag_duplicates(remote_higher, remote, ldup, rdup):
            rindices = match_indices(local, remote, lambda s: s[:, 0] >> 7 == 0)
            # The copy in the shard with the lower index is removed.
            ldup, rdup = jax.lax.cond(
                remote_higher,
                lambda l, r: (l | (rindices != m), r),
                lambda l, r: (l, r.at[rindices].set(True)),
                ldup, rdup
            )
            return ldup, rdup

        def check(t, remote, ldup, rdup):
            # Each pair of shards must be compared once. At t = n / 2 (even n), device i and device
            # i + n / 2 hold each other's shards; the lower-indexed one does the work.
            # The remote shard has the higher index unless the ring wrapped around.
            remote_higher = my_idx + t < nshards
            active = (2 * t < nshards) | remote_higher
            return jax.lax.cond(
                active,
                flag_duplicates,
                lambda rh, r, ld, rd: (ld, rd),
                remote_higher, remote, ldup, rdup
            )

        def step(t, carry):
            remote, ldup, rdup = carry
            # Issue the transfer first so that it can overlap with the sort
            next_remote = jax.lax.ppermute(remote, axes, perm_next)
            ldup, rdup = check(t, remote, ldup, rdup)
            # The flags of the remote shard travel with it
            return next_remote, ldup, jax.lax.ppermute(rdup, axes, perm_next)

        # Initialize from local so that the carries are device-varying
        ldup = jnp.zeros_like(local[:, 0], dtype=bool)
        remote = jax.lax.ppermute(local, axes, perm_next)  # shard (my_idx + 1) % n
        rdup = jnp.zeros_like(ldup)
        remote, ldup, rdup = jax.lax.fori_loop(1, nsteps, step, (remote, ldup, rdup))
        ldup, rdup = check(nsteps, remote, ldup, rdup)
        # rdup now belongs to shard (my_idx + nsteps) % n
        ldup |= jax.lax.ppermute(rdup, axes, perm_home)

        # Overwrite entries flagged as duplicates with 255
        remove_idx = jnp.where(ldup, jnp.arange(m), m)  # m -> ignored
        return local.at[remove_idx].set(255)

    return _local(states_p)


@jax.jit(static_argnames=["unique_input", "bundle"])
def get_xsource(
    xsignature: NDArray[np.uint8],
    states_p: PackedStateList,
    unique_input: bool = True,
    bundle: int = 1,
) -> jax.Array:
    """Return the X source indices of the X signature.

    If `states_p` is sharded along axis 0, the matching is done shard by shard (see
    `_get_xsource_sharded`). In this case `bundle` is the number of remote shards to be compared
    with the local shard at once; it must divide the number of shards and is ignored otherwise.
    """
    if not unique_input:
        states_p = uniquify_states(states_p)

    if (axes := _states_sharding_axes(states_p)) is not None:
        logdebug("Calling _get_xsources_sharded from get_xsource with bundle factor %d", bundle)
        return _get_xsources_sharded(xsignature[None], states_p, axes, bundle)[0]

    mapped_states = jnp.bitwise_xor(states_p, xsignature)  # S^X
    xsource = match_indices(states_p, mapped_states, lambda s: s[:, 0] >> 7 == 0)
    return xsource


@jax.jit(static_argnames=["unique_input", "bundle"])
def get_xsources(
    xsignatures: NDArray[np.uint8],
    states_p: PackedStateList,
    unique_input: bool = True,
    bundle: int = 1,
) -> jax.Array:
    """Return the stacked outputs of `get_xsource` for all rows of `xsignatures`.

    The result has shape `[L, N]` for `xsignatures` of shape `[L, Q]`. If `states_p` is sharded
    along axis 0, the data transfers between devices are shared among all `L` signatures: each
    remote shard (or bundle of shards, see `bundle`) is transferred once and then compared with the
    local shard for all signatures in turn, instead of the whole ring of transfers being repeated
    `L` times (see `_get_xsources_sharded`). Otherwise this is a loop over `get_xsource`.
    """
    if not unique_input:
        states_p = uniquify_states(states_p)

    if (axes := _states_sharding_axes(states_p)) is not None:
        logdebug("Calling _get_xsources_sharded from get_xsources with bundle factor %d", bundle)
        return _get_xsources_sharded(xsignatures, states_p, axes, bundle)

    return jax.lax.scan(
        lambda _, x: (None, get_xsource(x, states_p, bundle)), None, xsignatures
    )[1]


def _get_xsources_sharded(
    xsignatures: NDArray[np.uint8],
    states_p: PackedStateList,
    axes: str | tuple[str, ...],
    bundle: int = 1,
) -> jax.Array:
    """Sharded version of get_xsource for multiple X signatures.

    `states_p` is split along axis 0 into `n` contiguous shards of `m` rows each. The rows must be
    unique (except for filler rows), but their order within and across shards does not matter. Each
    device visits all `n` shards of `B` (its own first, then the others, brought in with
    `ppermute`) in `n / c` steps, where `c` is `bundle`. In each step `c` shards `R_1, ..., R_c`
    are transferred once, and then, for each of the `L` rows `x` of `xsignatures` in turn, they are
    compared with `S_loc ^ x` via `match_indices`. The returned indices point to locations in the
    bundled remote shards where rows that match those of `S_loc ^ x` were found. The final X source
    indices are obtained by shifting these indices by an offset.

    Each device sorts `L n / c` arrays of length `(c + 1)m` instead of `L n` arrays of length `2m`,
    and the number of `ppermute` calls is independent of `L`. Larger `c` is faster as long as
    sorting time is nearly linear in the array length, but requires `c` times more memory and a
    sort of `(c + 1)m` rows must be supported by the backend. Filler rows (first byte >= 128, see
    `uniquify_states`) always get -1. The result has shape `[L, N]`, is sharded along `axes` in
    axis 1, and holds int32 (int64 if n m > 2**31) indices.
    """
    axes = (axes,) if isinstance(axes, str) else tuple(axes)
    mesh = get_abstract_mesh()
    nshards = int(np.prod([mesh.shape[axis] for axis in axes]))
    if bundle == 0:
        bundle = nshards
    if bundle < 1 or nshards % bundle != 0:
        raise ValueError(f"bundle ({bundle}) must be a positive divisor of the number of shards")
    states_size, nbytes = states_p.shape
    m = states_size // nshards
    nremote = bundle * m
    nsteps = nshards // bundle

    index_dtype = np.int32 if states_size <= 2**31 else np.int64
    logdebug("Index dtype is %s for states_p size of %d", str(index_dtype), states_size)

    @jax.shard_map(in_specs=(P(), P(axes, None)), out_specs=P(None, axes))
    def _local(xsigs, local):
        nsigs = xsigs.shape[0]
        my_idx = jax.lax.axis_index(axes)
        iota = jax.lax.iota(np.int32, m)

        def match(remotes, xsig, out_k, istep):
            mapped = jnp.bitwise_xor(local, xsig)
            xsource = match_indices(mapped, remotes, lambda s: s[:, 0] >> 7 == 0)
            target = jnp.where(xsource != nremote, iota, m)  # m -> ignored        
            return set_out(out_k, target, xsource, my_idx, istep)

        def match_all(remotes, istep, out):
            remotes = remotes.reshape(nremote, nbytes)
            return jax.lax.fori_loop(
                0,
                nsigs,
                lambda k, out: out.at[k].set(match(remotes, xsigs[k], out[k], istep)),
                out
            )

        # Initialize from local so that the carry is device-varying
        out = jnp.broadcast_to(
            jnp.full_like(local[:, 0], index_dtype(states_size), dtype=index_dtype),
            (nsigs, m)
        )

        if bundle == nshards:
            def set_out(out_k, target, xsource, my_idx, istep):
                return out_k.at[target].set(xsource)

            remotes = jax.lax.all_gather(local, axes, tiled=True)

        else:
            def set_out(out_k, target, xsource, my_idx, istep):
                offset = (my_idx + istep * bundle) * m
                return out_k.at[target].set((xsource + offset) % states_size)

            def shift(shards, distance):
                # Device i receives from device i + distance
                perm = [(i, (i - distance) % nshards) for i in range(nshards)]
                return jax.lax.ppermute(shards, axes, perm)

            def step(istep, carry):
                remotes, out = carry
                # Issue the transfer first so that it can overlap with the sorts
                next_remotes = shift(remotes, bundle)
                return next_remotes, match_all(remotes, istep, out)

            # In step i, remote shard j holds shard (my_idx + i * c + j) % n
            remotes = jnp.stack([local] + [shift(local, j) for j in range(1, bundle)])
            remotes, out = jax.lax.fori_loop(0, nsteps - 1, step, (remotes, out))

        return match_all(remotes, nsteps - 1, out)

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


def _states_sharding_axes(states_p: PackedStateList) -> str | tuple[str, ...] | None:
    """Return the mesh axes along which axis 0 of states_p is sharded, or None."""
    if get_abstract_mesh().empty:
        return None
    spec = jax.typeof(states_p).sharding.spec
    if len(spec) > 0 and spec[0] is not None:
        return spec[0]
    return None


LOG = logging.getLogger(__name__)

def loginfo(msg, *args):
    if jax.process_index() == 0:
        LOG.info(msg, *args)

def logdebug(msg, *args):
    if jax.process_index() == 0:
        LOG.debug(msg, *args)
