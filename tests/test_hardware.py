"""Helpers of the IBM hardware experiment: bit order, readout correction,
parameter-shift gradients from counts, and SWAP-free placement."""
import numpy as np
import pytest

from bp.ansatz import hea, init_uniform, observable
from bp.hardware import apply_matrices, best_chain, counts_to_probs, ps_gradients
from bp.qiskit_backend import hea_circuit
from bp.sim import zero_state


def test_counts_bit_order():
    # Qiskit: rightmost character = qubit 0. Big-endian index: qubit 0 most significant.
    p = counts_to_probs({"001": 3, "100": 1}, 3)      # "001" -> qubit 0 = 1 -> index 0b100 = 4
    assert p[4] == pytest.approx(0.75) and p[1] == pytest.approx(0.25)


def test_readout_inverse_recovers_probabilities():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(8), size=5)
    mats = [np.array([[0.97, 0.05], [0.03, 0.95]]), np.array([[0.99, 0.02], [0.01, 0.98]]),
            np.array([[0.96, 0.04], [0.04, 0.96]])]
    noisy = apply_matrices(p, mats)
    assert noisy.sum(axis=1) == pytest.approx(np.ones(5))
    back = apply_matrices(noisy, [np.linalg.inv(m) for m in mats])
    assert back == pytest.approx(p, abs=1e-12)


@pytest.mark.parametrize("cost", ["global", "local"])
def test_parameter_shift_from_probabilities_matches_adjoint(cost):
    n, L, draws = 3, 2, 6
    circ = hea(n, L)
    theta = init_uniform(np.random.default_rng(1), (draws, circ.n_params))
    sets = []
    for th in theta:
        for s in (1, -1):
            t = th.copy()
            t[0] += s * np.pi / 2
            sets.append(t)
    probs = circ.probabilities(np.array(sets), zero_state(n, 2 * draws))
    g, floor = ps_gradients(probs, observable(n, cost), draws, shots=None)
    _, exact = circ.expval_and_grad(theta, zero_state(n, draws), observable(n, cost))
    assert g == pytest.approx(-exact[:, 0], abs=1e-10)      # dC/dtheta = -d<O>/dtheta
    assert floor == 0.0


@pytest.mark.parametrize("n", [4, 8])
def test_chain_placement_has_no_swaps(n):
    fp = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from qiskit.transpiler import generate_preset_pass_manager
    backend = fp.FakeFez()
    chain, info = best_chain(backend, n)
    assert len(set(chain)) == n and info["gate"] == "cz"
    L = 3
    qc, _, _ = hea_circuit(n, L, encode=False, measure=True)
    isa = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=chain,
                                       seed_transpiler=0).run(qc)
    ops = isa.count_ops()
    assert ops.get("cz", 0) == (n - 1) * L and "swap" not in ops
