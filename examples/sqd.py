"""Sample-based quantum diagonalization example.

This script will generate a random Hamiltonian for a given number of qubits, and perform a subspace
diagonalization by projecting it over randomly chosen Hilbert space dimensions.

To run in an HPC using MPI, define a job that spans 2^n nodes and execute this script under mpirun
from each node. With PBS (e.g. Miyabi), the job script would look like this:

job.sh
----------------------------------------
#!/bin/bash
#PBS -q regular-g
#PBS -W group_list=group
#PBS -j oe
#PBS -l select=8:mpiprocs=1
#PBS -l walltime=01:00:00

source venv/bin/activate
cd rqutils/examples
mpirun python sqd.py 32 --gpus mpi
----------------------------------------
"""

import itertools
import logging
import os
import sys
import time
from argparse import ArgumentParser

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.mesh_utils import create_hybrid_device_mesh
from jax.sharding import AxisType, Mesh, get_abstract_mesh
from jax.sharding import PartitionSpec as P
from qiskit.quantum_info import SparsePauliOp

from rqutils.paulis.symplectic import PauliSumXZ
from rqutils.sqd import SQDOptions, run_sqd

LOG = logging.getLogger(__name__)


def initialize_random(
    num_qubits: int,
    num_paulis: int,
    subspace_frac: float,
    seed: int = 0,
) -> tuple[SparsePauliOp, np.ndarray]:
    """Construct a random Pauli Hamiltonian and a list of basis states.
    
    Projection subspace is specified as a binary array of type uint8. Array ordering follows the
    Qiskit convention (big endian): the rightmost digit is the least significant and corresponds to
    qubit 0.

    Args:
        num_qubits: Number of qubits in the returned Pauli op.
        num_paulis: Number of Pauli terms in the Hamiltonian.
        subspace_frac: Number of states to generate, as a fraction of the total Hilbert space
            dimensionality.
        seed: Seed for the pseudo-random number generator used to select the qubits to embed to.

    Returns:
        Pauli op of the Hamiltonian and a list of randomly selected computational basis states.
    """
    rng = np.random.default_rng(seed)

    num_samples = int((2**num_qubits) * subspace_frac)
    states = rng.choice(2, size=(num_samples, num_qubits)).astype(np.uint8)
    states_p = np.packbits(np.pad(states.astype(np.uint8), {1: (1, 0)}), axis=1)

    # Construct random Paulis and coefficients
    paulis = [
        "".join("IXYZ"[ip] for ip in row)
        for row in rng.choice(4, size=(num_paulis, num_qubits))
    ]
    coeffs = rng.uniform(-1.0, 1.0, size=num_paulis)

    return SparsePauliOp(paulis, coeffs), states_p


def initialize_tfim(
    num_qubits: int,
    num_active: int,
    hx: float,
    subspace_frac: float,
    seed: int = 0,
) -> tuple[SparsePauliOp, np.ndarray]:
    """Construct an embedded transverse-field Ising model Hamiltonian and a full list of basis
    states.
    
    Args:
        num_qubits: Number of qubits in the returned Pauli op.
        num_active: Actual number of spins in the Ising model.
        hx: Strength of the transverse field.
        subspace_frac: Fraction of 2**num_qubits of the number of additional redundant bit strings.
        seed: Seed for the pseudo-random number generator used to select the qubits to embed to.

    Returns:
        Pauli op of the embedded Hamiltonian and the ordered list of computational basis states.
    """
    rng = np.random.default_rng(seed)

    embedding = np.sort(rng.choice(num_qubits, num_active, replace=False))
    num_bytes = np.ceil((num_qubits + 1) / 8).astype(int)

    mesh = get_abstract_mesh()

    num_add = 0
    if subspace_frac > 0.0:
        num_add = int(2**num_active * subspace_frac)
    if mesh.size > 1 and (r := num_add % mesh.size) != 0:
        num_add += mesh.size - r

    loginfo("Generating states list (%d+%d)", 2**num_active, num_add)

    @jax.jit
    def generate_indices():
        key = jax.random.key(seed)
        indices = jax.random.permutation(key, 2**num_active)
        if num_add > 0:
            key = jax.random.split(key)[0]
            add_indices = jax.random.choice(key, 2**num_active, (num_add,))
            indices = jnp.concatenate([indices, add_indices])
        return indices

    @jax.jit
    def embed_bits(indices, emb):
        states_p = jnp.zeros(indices.shape + (num_bytes,), dtype=np.uint8)
        for ibit, pos in enumerate(emb):
            ibyte = num_bytes - pos // 8 - 1
            states_p = states_p.at[:, ibyte].add(
                (((indices >> ibit) & 1) << (pos % 8)).astype(np.uint8)
            )
        return states_p

    if (mesh := get_abstract_mesh()).empty:
        @jax.jit
        def make_states_list(emb):
            return embed_bits(generate_indices(), emb)
        
    else:
        @jax.jit
        @jax.shard_map(in_specs=(P(None),), out_specs=P(mesh.axis_names, None))
        def make_states_list(emb):
            block_size = 2**num_active // mesh.size
            start = block_size * jax.lax.axis_index(mesh.axis_names)
            indices = jax.lax.dynamic_slice(
                generate_indices(),
                (start,),
                (block_size,)
            )
            return embed_bits(indices, emb)

    states_p = make_states_list(embedding)

    loginfo("Defining the Hamiltonian")

    paulis = []
    for pos1, pos2 in itertools.pairwise(embedding):
        paulis.append(
            "I" * (num_qubits - pos2 - 1) + "Z" + "I" * (pos2 - pos1 - 1) + "Z" + "I" * pos1
        )
    paulis.append(
        "I" * (num_qubits - embedding[-1] - 1)
        + "Z"
        + "I" * (embedding[-1] - embedding[0] - 1)
        + "Z"
        + "I" * embedding[0]
    )
    for pos in embedding:
        paulis.append("I" * (num_qubits - pos - 1) + "X" + "I" * pos)

    coeffs = [-1.0] * num_active + [hx] * num_active

    return SparsePauliOp(paulis, coeffs), states_p


def setup_mpi():
    jax.distributed.initialize(cluster_detection_method="mpi4py")
    loginfo("Parallelizing over MPI")

    axis_names = ("x", "y")
    unique_slices = {getattr(d, "slice_index", 0) for d in jax.devices()}
    num_slices = len(unique_slices)
    ndev_per_slice = jax.device_count() // num_slices
    inner_mesh_shape = (1, ndev_per_slice)
    outer_mesh_shape = (num_slices, 1)
    loginfo("Inner mesh shape: %s, outer mesh shape: %s", inner_mesh_shape, outer_mesh_shape)
    return Mesh(
        create_hybrid_device_mesh(inner_mesh_shape, outer_mesh_shape),
        axis_names=axis_names,
        axis_types=(AxisType.Explicit,) * 2,
    )


def setup_multigpu(gpus: str, localmpi: bool):
    if localmpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus.split(",")[comm.Get_rank()]
        jax.distributed.initialize("localhost:10000", comm.Get_size(), comm.Get_rank())
        loginfo("Using MPI for local inter-process communication")
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus

    if (ndev := jax.device_count()) == 1:
        loginfo("Using GPU %s", gpus)
        return None
    
    loginfo("Parallelizing over GPUs %s", gpus)
    axis_names = ("x",)
    return jax.make_mesh((ndev,), axis_names, axis_types=(AxisType.Explicit,))


def loginfo(msg, *args):
    if jax.process_index() == 0:
        LOG.info(msg, *args)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("num_qubits", metavar="NUM", type=int, default=30, help="Number of qubits.")
    parser.add_argument(
        "--tfim",
        metavar="Q",
        type=int,
        help="Diagonalize a Q-qubit TFIM Hamiltonian embedded in the larger num_qubits Hilbert space.",
    )
    parser.add_argument("--hx", type=float, default=1.0, help="Transverse field strength")
    parser.add_argument(
        "--num-paulis", metavar="NUM", type=int, default=100, help="Number of terms in the Hamiltonian."
    )
    parser.add_argument(
        "--subspace-frac",
        metavar="FRACTION",
        type=float,
        default=0.01,
        help="Relative dimensionality of the projection subspace. For --tfim Q, number of redundant" \
        " bit strings as a fraction of 2**Q.",
    )
    parser.add_argument("--x-cache", type=int, default=1, help="X cache strategy.")
    parser.add_argument("--z-cache", type=int, default=0, help="Z cache strategy.")
    parser.add_argument(
        "--shard-bundle",
        type=int,
        default=0,
        help="Number of shards to stage on the local device at once in apply_x."
    )
    parser.add_argument(
        "--xsource-bundle",
        type=int,
        default=1,
        help="Number of remote shards to compare with the local shard at once in get_xsource.",
    )
    parser.add_argument("--maxiter", type=int, default=1000, help="Maxiter parameter of LOCG.")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed.")
    parser.add_argument("--tol", type=float, help="LOCG convergence tolerance.")
    parser.add_argument(
        "--gpus", metavar="LIST", help='Comma-separated list of device IDs (e.g. "0,1,2,3") or "mpi".'
    )
    parser.add_argument("--out", default="sqd.h5", help="Output file name.")
    parser.add_argument("--localmpi", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--log-level", default="INFO", help="Logging verbosity level.")
    options = parser.parse_args()

    log_level = getattr(logging, options.log_level.upper())

    jax.config.update("jax_enable_x64", True)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    if options.gpus:
        if options.gpus == "mpi":
            mesh = setup_mpi()            
        else:
            mesh = setup_multigpu(options.gpus, options.localmpi)
        jax.set_mesh(mesh)

    if options.tfim:
        hop, states_p = initialize_tfim(
            options.num_qubits, options.tfim, options.hx, options.subspace_frac, options.seed
        )
    else:
        hop, states_p = initialize_random(
            options.num_qubits, options.num_paulis, options.subspace_frac, options.seed
        )

    hamiltonian = PauliSumXZ.from_paulisum(hop, add_padding=True)

    if options.tol is None:
        options.tol = float(np.finfo(np.float64).eps)

    sqd_options = SQDOptions(
        return_eigvec=False,
        return_niter=True,
        cache_strategy=(options.x_cache, options.z_cache),
        shard_bundle=options.shard_bundle,
        xsource_bundle=options.xsource_bundle,
        locg_maxiter=options.maxiter,
        locg_tol=options.tol,
    )
    loginfo("Starting SQD run with options %s", str(sqd_options))

    start = time.time()
    if options.profile:
        jax.profiler.start_trace(options.profile)

    eigval, niter = run_sqd(
        hamiltonian, states_p, options=sqd_options, log_level=log_level
    )

    if options.profile:
        jax.profiler.stop_trace()
    end = time.time()

    loginfo(
        "SQD (%s) completed in %.2f seconds with %d iterations in LOCG. Ground-state energy %.6f",
        "TFIM" if options.tfim else "random",
        end - start,
        niter,
        eigval
    )

    if jax.process_index() == 0:
        with h5py.File(options.out, "w") as out:
            out.attrs["num_qubits"] = options.num_qubits
            out.attrs["tfim"] = options.tfim
            out.attrs["hx"] = options.hx
            out.attrs["num_paulis"] = options.num_paulis
            out.attrs["subspace_frac"] = options.subspace_frac
            out.attrs["x_cache"] = options.x_cache
            out.attrs["z_cache"] = options.z_cache
            out.attrs["shard_bundle"] = options.shard_bundle
            out.attrs["xsource_bundle"] = options.xsource_bundle
            out.attrs["maxiter"] = options.maxiter
            out.attrs["tol"] = options.tol
            out.attrs["ndev"] = jax.device_count()
            out.attrs["mpi"] = options.gpus == "mpi"
            out.create_dataset("eigval", data=eigval)
            out.create_dataset("niter", data=niter)
            out.create_dataset("time", data=end - start)
