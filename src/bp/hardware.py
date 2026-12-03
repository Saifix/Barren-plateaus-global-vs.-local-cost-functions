"""Helpers for running the HEA gradient experiment on an IBM backend (real or fake).

* ``best_chain``: the linear chain of physical qubits with the lowest summed
  two-qubit-gate and readout error, so every brickwork CZ is a native coupling
  and the transpiler inserts no SWAPs.
* ``counts_to_probs``: Qiskit counts -> big-endian probability vector (qubit 0 =
  most significant bit, the convention of ``bp.sim``).
* ``readout_matrices`` / ``apply_matrices``: per-qubit assignment matrices from
  the backend calibration and their (inverse) application to probability vectors.
* ``ps_gradients``: parameter-shift gradients, their shot-noise floor and
  bootstrap intervals from a batch of probability vectors.
"""
from __future__ import annotations

import numpy as np

TWO_QUBIT_GATES = ("cz", "ecr", "cx")


def two_qubit_gate(backend) -> str:
    for g in TWO_QUBIT_GATES:
        if g in backend.target.operation_names:
            return g
    raise ValueError(f"no supported two-qubit gate in {backend.target.operation_names}")


def _err(props, key):
    if props is None or props.error is None:
        return None
    return float(props.error)


def best_chain(backend, n: int, max_paths: int = 3_000_000):
    """Lowest-error simple path of n physical qubits in the coupling map.

    Cost = sum of two-qubit-gate errors along the path + sum of readout errors.
    Qubits or edges without a calibrated error are skipped.
    """
    t = backend.target
    g2 = two_qubit_gate(backend)
    edge_err = {}
    for qargs, p in t[g2].items():
        e = _err(p, "error")
        if e is None or e >= 1:
            continue
        a, b = qargs
        key = (min(a, b), max(a, b))
        edge_err[key] = min(e, edge_err.get(key, 1.0))
    ro_err = {}
    for qargs, p in t["measure"].items():
        e = _err(p, "error")
        if e is not None and e < 0.5:
            ro_err[qargs[0]] = e
    nbrs = {}
    for a, b in edge_err:
        if a in ro_err and b in ro_err:
            nbrs.setdefault(a, []).append(b)
            nbrs.setdefault(b, []).append(a)

    best, seen = None, 0
    if n == 1:
        q = min(ro_err, key=ro_err.get)
        return [q], dict(physical_qubits=[q], sum_2q_error=0.0, sum_readout_error=ro_err[q], gate=g2)

    def dfs(path, cz):
        nonlocal best, seen
        if len(path) == n:
            seen += 1
            ro = sum(ro_err[q] for q in path)
            if best is None or cz + ro < best[0]:
                best = (cz + ro, list(path), cz, ro)
            return
        if seen >= max_paths:
            return
        for nb in nbrs.get(path[-1], []):
            if nb not in path:
                e = edge_err[(min(path[-1], nb), max(path[-1], nb))]
                path.append(nb)
                dfs(path, cz + e)
                path.pop()

    for start in sorted(nbrs):
        dfs([start], 0.0)
    if best is None:
        raise RuntimeError(f"no chain of {n} calibrated qubits found")
    # a path and its reverse have equal cost; keep the orientation with the smaller first index
    path = best[1] if best[1][0] < best[1][-1] else best[1][::-1]
    return path, dict(physical_qubits=path, sum_2q_error=best[2], sum_readout_error=best[3], gate=g2)


def readout_matrices(backend, qubits):
    """Per-qubit assignment matrices A[measured, prepared] from the calibration.

    Uses prob_meas1_prep0 / prob_meas0_prep1 when the backend reports them,
    otherwise a symmetric matrix from the target's measure error.
    """
    mats = []
    props = None
    try:
        props = backend.properties()
    except Exception:  # noqa: BLE001  (some backends have no properties())
        props = None
    for q in qubits:
        p10 = p01 = None
        if props is not None:
            try:
                p10 = props.qubit_property(q, "prob_meas1_prep0")[0]
                p01 = props.qubit_property(q, "prob_meas0_prep1")[0]
            except Exception:  # noqa: BLE001
                p10 = p01 = None
        if p10 is None or p01 is None:
            e = float(backend.target["measure"][(q,)].error)
            p10 = p01 = e
        mats.append(np.array([[1 - p10, p01], [p10, 1 - p01]]))
    return mats


def apply_matrices(probs, mats):
    """Apply one 2x2 matrix per qubit to big-endian probability vectors (B, 2**n)."""
    B, n = probs.shape[0], len(mats)
    t = probs.reshape((B,) + (2,) * n)
    for q, A in enumerate(mats):
        t = np.moveaxis(np.tensordot(A, t, axes=([1], [q + 1])), 0, q + 1)
    return t.reshape(B, -1)


def counts_to_probs(counts: dict, n: int) -> np.ndarray:
    """Qiskit counts (rightmost character = classical bit 0 = logical qubit 0)
    -> big-endian probability vector of length 2**n."""
    p = np.zeros(2 ** n)
    total = 0
    for bitstring, c in counts.items():
        bits = bitstring.replace(" ", "")
        p[int(bits[::-1], 2)] += c
        total += c
    return p / total


def ps_gradients(probs, obs, draws: int, shots: int | None):
    """Parameter-shift gradients dC/dtheta (C = 1 - <O>) from probability vectors.

    ``probs`` has shape (draws * 2, 2**n), ordered (draw, +/-). Returns
    ``(g, floor)``: the per-draw gradients and the shot-noise variance that
    ``shots``-shot sampling adds to each estimate, averaged over draws
    (0 if ``shots`` is None).
    """
    f = (probs @ obs).reshape(draws, 2)
    g = -(f[:, 0] - f[:, 1]) / 2
    if shots is None:
        return g, 0.0
    s2 = (probs @ obs ** 2 - (probs @ obs) ** 2).reshape(draws, 2)
    floor = float((s2[:, 0] + s2[:, 1]).mean() / (4 * shots))
    return g, floor


def boot_var_ci(x, rng, n_boot: int = 1000):
    m = len(x)
    bs = np.array([x[rng.integers(0, m, m)].var(ddof=1) for _ in range(n_boot)])
    return np.percentile(bs, [2.5, 97.5])
