"""Every experimental constant in one place (the report's Methods quotes these)."""
from . import N_FOLDS, SEED  # noqa: F401

# Gradient-variance sweep
VAR_NS = [2, 4, 6, 8, 10, 12, 14]
VAR_DEPTHS = ["1", "log", "n"]       # L = 1, ceil(log2 n), n
VAR_DRAWS = 200
VAR_DRAWS_LARGE = 2000               # for n >= VAR_LARGE_FROM: the global-cost gradient is
VAR_LARGE_FROM = 10                  # heavy-tailed (top 5 of 1000 draws carry ~65% of the
                                     # variance), so 200 draws give a CI spanning >10x at n = 14
VAR_K_FIXED = 0                      # R_Y on qubit 0, first layer
N_BOOT = 1000


def var_draws(n: int) -> int:
    return VAR_DRAWS_LARGE if n >= VAR_LARGE_FROM else VAR_DRAWS

# Classifier
CLF_NS = [4, 6, 8, 10]               # PCA components = qubits; L = ceil(log2 n)
EPOCHS = 60
BATCH = 32
LR_QUANTUM = 0.05
LR_MLP = 0.01
INIT_SEEDS = [SEED + 100 * r for r in range(3)]   # spaced seeds (NB11)
SHOTS = 2048                         # sampled (Aer) evaluation of every trained model

# Shot-based training (H4): finite-shot parameter-shift gradients, Brier loss
SHOT_NS = [4, 6, 8]
SHOTS_TRAIN = 1024                   # shots per circuit per gradient evaluation
SHOT_EPOCHS = 30

# ---------------------------------------------------------------- Week 2
# H3: initializations on the identity-block HEA, ib_hea(n, D), D = ceil(log2 n)
INIT_NS = [2, 4, 6, 8, 10, 12, 14]
INIT_KINDS = ["uniform", "reduced", "identity"]
REDUCED_SCALES_ABLATION = [0.25, 0.5]   # x pi / sqrt(L); main run uses 1.0 (a = pi / sqrt(L))

# H3: the teacher-state training task
TASK_NS = [4, 6, 8, 10, 12]
TASK_SHOT_NS = [4, 6, 8, 10]          # shot-noise runs (n = 12: exact only, cost)
TASK_SEEDS = [SEED + 100 * r for r in range(10)]
TASK_ITERS = 300
TASK_LR = 0.05
TASK_SHOTS = 1024
TASK_TARGET = 0.1                       # success = C_G <= 0.1 (fidelity >= 0.9)

# H4 continued: Run C (n = 10, 1024 shots) and the shot-budget ablation (Run D)
RUN_C_NS = [10]
RUN_D_N = 8
RUN_D_SHOTS = [32, 128]

# Noise (density-matrix simulator, HEA, |0...0> input, uniform init)
NOISE_NS = [2, 4, 6, 8]
NOISE_DRAWS = 200
NOISE_P2 = 0.01                         # two-qubit channel strength; one-qubit = P2 / 10
NOISE_DEPTH_N = 6
NOISE_DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12]
NOISE_STRENGTHS = [0.001, 0.003, 0.01, 0.03, 0.1]   # two-qubit strength, n = 6, L = 6

# IBM fake-backend noise model (Aer, density matrix, exact probabilities)
FAKE_BACKEND = "FakeFez"
FAKE_NS = [2, 4, 6, 8]
FAKE_DRAWS = 200
HW_SHOTS = 4096                         # used for the shot-noise floor (Week 3 setting)

# ---------------------------------------------------------------- Week 3
# Q1: the shot budget as a hyperparameter
SHOT_GRID = [256, 1024, 5000, 10000]    # shots per circuit (parameter-shift estimate)
SHOT_VAR_L = "log"                      # depth for the shot-budget variance study
SHOT_TASK_NS = [6, 8, 10]               # teacher task, uniform init, all of SHOT_GRID
SHOT_TASK_N12_SHOTS = [1024, 10000]     # n = 12: tests the predicted stall at 1024 shots
SHOT_TASK_N12_SEEDS = 5                 # first 5 of TASK_SEEDS (one run ~2.5 h)

# Q2: analytical (Pauli-path) noise model vs. simulation
MODEL_NS = [4, 6, 8, 10]                # regime map; theta_1 only for n >= 9
MODEL_DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20]
MODEL_P2 = [0.001, 0.003, 0.01, 0.03]

# IBM quantum hardware: parameter-shift gradient of theta_1 at the first HW_DRAWS
# of the FakeFez draws (same parameters as the device noise model), L = ceil(log2 n).
# Budget: sum_n 2 * HW_DRAWS circuits x HW_RUN_SHOTS shots (240 circuits, ~0.5M shots),
# well inside the 10-minute monthly Open Plan allowance. FakeFez put the 4096-shot
# floor >= 400x below the signal at n <= 6, so 2048 shots keep a >= 200x margin.
HW_NS = [2, 4, 6]
HW_DRAWS = 40
HW_RUN_SHOTS = 2048

# Hardware extension (H1 on hardware at the sizes where the costs separate):
# fresh uniform draws, theta_1, L = ceil(log2 n). n = 12 gets 4096 shots because
# the noiseless global cost needs N* ~ 790 shots for SNR = 1 there (Week 3, Q1).
# ~1.47M shots, ~390 s of QPU time at the main job's measured 0.265 ms per shot.
HW_EXT_NS = [8, 10, 12]
HW_EXT_DRAWS = 90
HW_EXT_SHOTS = {8: 2048, 10: 2048, 12: 4096}
HW_BUDGET_FRACTION = 0.9
# Hardware depth point (Q2 on hardware): noise-induced flattening at n = 6, L = 12
# (60 CZs), the deepest point of the Week-2 depth study; uses the remaining allowance.
HW_DEEP_N = 6
HW_DEEP_L = 12
HW_DEEP_DRAWS = 60
HW_DEEP_SHOTS = 2048        # refuse to submit beyond this share of the remaining QPU time
