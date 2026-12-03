"""IBM quantum hardware: gradient variance of the global and local cost.

Parameter-shift gradient of theta_1 (R_Y on qubit 0, first layer) for the
standard HEA from |0...0>, L = ceil(log2 n). Both costs come from the same
Z-basis counts. Each circuit is placed on the lowest-error linear chain of the
device (current calibration), so every brickwork CZ is native and no SWAPs are
inserted. The noiseless reference is computed exactly at the same parameters.

Two runs (``--set``):
  main  n in HW_NS, the first HW_DRAWS draws of the FakeFez experiment
        (week2/experiments/11), so hardware, device noise model and noiseless
        simulation share their parameters; HW_RUN_SHOTS shots per circuit.
  ext   n in HW_EXT_NS, HW_EXT_DRAWS fresh uniform draws, HW_EXT_SHOTS[n] shots:
        H1 on hardware at the sizes where the two costs separate.
  deep  n = HW_DEEP_N at depth L = HW_DEEP_L (not log n), HW_DEEP_DRAWS draws:
        noise-induced flattening with depth (Q2) on hardware.

Usage (run from the repository root):
  python week3/experiments/15_ibm_hardware.py dry-run [--set ext]          # local, FakeFez, no account
  python week3/experiments/15_ibm_hardware.py submit [BACKEND] [--set ext] # submit (least busy if no name)
  python week3/experiments/15_ibm_hardware.py status [--set ext]
  python week3/experiments/15_ibm_hardware.py fetch [--set ext]            # download counts and analyze
  python week3/experiments/15_ibm_hardware.py analyze [dry-run] [--set ext]# re-analyze saved counts

Needs a saved IBM Quantum account for submit/status/fetch:
  QiskitRuntimeService.save_account(token="<API key>", set_as_default=True)

results/<tag>_job.json     backend, job id, layouts, calibration snapshot, QPU usage
results/<tag>_counts.json  raw counts of every circuit
results/<tag>.csv          variances, intervals, shot-noise floor, noiseless reference
with <tag> = hardware | hardware_ext | hardware_deep, plus a _dryrun suffix for the FakeFez runs.
"""
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bp import SEED
from bp.ansatz import depth_log, hea, init_uniform, observable
from bp.config import (FAKE_BACKEND, FAKE_DRAWS, HW_BUDGET_FRACTION, HW_DEEP_DRAWS, HW_DEEP_L, HW_DEEP_N,
                       HW_DEEP_SHOTS, HW_DRAWS, HW_EXT_DRAWS, HW_EXT_NS, HW_EXT_SHOTS, HW_NS, HW_RUN_SHOTS,
                       N_BOOT)
from bp.data import results_dir
from bp.hardware import (apply_matrices, best_chain, boot_var_ci, counts_to_probs, ps_gradients,
                         readout_matrices)
from bp.qiskit_backend import hea_circuit
from bp.sim import zero_state

K = 0          # theta_1: R_Y on qubit 0 in the first layer (as in every other experiment)
OUT = results_dir(3)
SEC_PER_SHOT = 130 / (240 * 2048)    # measured on ibm_fez by the main job (incl. overhead)


def _main_draws(n):
    L = depth_log(n)
    theta = init_uniform(np.random.default_rng([SEED, n, L, 13]), (FAKE_DRAWS, 2 * n * L))
    return L, theta[:HW_DRAWS]


def _ext_draws(n):
    L = depth_log(n)
    return L, init_uniform(np.random.default_rng([SEED, n, L, 15]), (HW_EXT_DRAWS, 2 * n * L))


def _deep_draws(n):
    return HW_DEEP_L, init_uniform(np.random.default_rng([SEED, n, HW_DEEP_L, 16]),
                                   (HW_DEEP_DRAWS, 2 * n * HW_DEEP_L))


SETS = {
    "main": dict(tag="hardware", ns=HW_NS, draws=HW_DRAWS, shots={n: HW_RUN_SHOTS for n in HW_NS},
                 make_draws=_main_draws),
    "ext": dict(tag="hardware_ext", ns=HW_EXT_NS, draws=HW_EXT_DRAWS, shots=HW_EXT_SHOTS,
                make_draws=_ext_draws),
    "deep": dict(tag="hardware_deep", ns=[HW_DEEP_N], draws=HW_DEEP_DRAWS, shots={HW_DEEP_N: HW_DEEP_SHOTS},
                 make_draws=_deep_draws),
}


def paths(spec, dry: bool):
    tag = spec["tag"] + ("_dryrun" if dry else "")
    return OUT / f"{tag}_job.json", OUT / f"{tag}_counts.json", OUT / f"{tag}.csv"


def shifted_sets(theta):
    """(draws * 2, P), ordered (draw, +/-): theta +- pi/2 e_K."""
    sets = []
    for th in theta:
        for sgn in (1, -1):
            s = th.copy()
            s[K] += sgn * np.pi / 2
            sets.append(s)
    return np.array(sets)


def estimated_seconds(spec):
    return sum(2 * spec["draws"] * spec["shots"][n] for n in spec["ns"]) * SEC_PER_SHOT


def base_shots(spec):
    return min(spec["shots"].values())


def build_pubs(backend, spec):
    from qiskit.transpiler import generate_preset_pass_manager
    pubs, meta = [], {}
    for n in spec["ns"]:
        L, theta = spec["make_draws"](n)
        chain, info = best_chain(backend, n)
        qc, _, _ = hea_circuit(n, L, encode=False, measure=True)
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                          initial_layout=chain, seed_transpiler=SEED)
        isa = pm.run(qc)
        ops = isa.count_ops()
        n2q = sum(ops.get(g, 0) for g in ("cz", "ecr", "cx"))
        if n2q != (n - 1) * L or "swap" in ops:
            raise RuntimeError(f"n={n}: expected {(n - 1) * L} native 2q gates, got {dict(ops)}")
        sets = shifted_sets(theta)
        values = sets[:, [p.index for p in isa.parameters]]   # column order = isa.parameters
        # one job needs one shot count: n with more shots repeat each row rep times
        # (merged in save_counts), e.g. 2 x 2048 = 4096
        rep = spec["shots"][n] // base_shots(spec)
        pubs.append((isa, np.repeat(values, rep, axis=0), base_shots(spec)))
        info.update(n=n, L=L, circuits=len(sets), shots=spec["shots"][n], depth=isa.depth(),
                    ops={k: int(v) for k, v in ops.items()},
                    readout_matrices=[m.tolist() for m in readout_matrices(backend, chain)])
        meta[str(n)] = info
        print(f"n={n} L={L} chain={chain} depth={isa.depth()} 2q={n2q} circuits={len(sets)} "
              f"shots={spec['shots'][n]}", flush=True)
    return pubs, meta


def save_counts(result, spec, path):
    counts = {}
    for n, pub_res in zip(spec["ns"], result):
        bits = pub_res.data.meas
        rep = spec["shots"][n] // base_shots(spec)
        merged = []
        for i in range(0, bits.shape[0], rep):       # merge the rep copies of each circuit
            c = {}
            for j in range(i, i + rep):
                for k, v in bits.get_counts(j).items():
                    c[k] = c.get(k, 0) + v
            merged.append(c)
        counts[str(n)] = merged
    path.write_text(json.dumps(counts))


def analyze(spec, dry: bool):
    job_path, counts_path, csv_path = paths(spec, dry)
    job = json.loads(job_path.read_text())
    counts = json.loads(counts_path.read_text())
    rows = []
    for n in spec["ns"]:
        L, theta = spec["make_draws"](n)
        sets = shifted_sets(theta)
        exact = hea(n, L).probabilities(sets, zero_state(n, len(sets)))
        raw = np.array([counts_to_probs(c, n) for c in counts[str(n)]])
        mats = [np.array(m) for m in job["layouts"][str(n)]["readout_matrices"]]
        corrected = apply_matrices(raw, [np.linalg.inv(m) for m in mats])
        shots = spec["shots"][n]
        for cost in ("global", "local"):
            o = observable(n, cost)
            for source, pr, s in (("noiseless", exact, None), ("hardware", raw, shots),
                                  ("hardware_readout_corrected", corrected, shots)):
                g, floor = ps_gradients(pr, o, spec["draws"], s)
                lo, hi = boot_var_ci(g, np.random.default_rng([SEED, n, 15]), N_BOOT)
                v = g.var(ddof=1)
                rows.append(dict(n=n, L=L, cost=cost, source=source, draws=spec["draws"], shots=s or 0,
                                 var=v, var_lo=lo, var_hi=hi, shot_floor=floor,
                                 var_minus_floor=v - floor, mean_abs_grad=np.abs(g).mean(),
                                 mean_cost=1 - (pr @ o).mean()))
    df = pd.DataFrame(rows)
    ref = df[df.source == "noiseless"].set_index(["n", "cost"])["var"]
    df["ratio_to_noiseless"] = df.apply(lambda r: r["var"] / ref[(r.n, r.cost)], axis=1)
    df.to_csv(csv_path, index=False)
    print(f"backend: {job['backend']}  job: {job.get('job_id')}  draws: {spec['draws']}  shots: {spec['shots']}")
    print(df.pivot_table(index="n", columns=["cost", "source"], values="var").to_string(float_format="%.2e"))
    print("\nshot-noise floor:")
    print(df[df.source == "hardware"].pivot_table(index="n", columns="cost", values="shot_floor")
          .to_string(float_format="%.2e"))
    gl = df.pivot_table(index=["n", "source"], columns="cost", values="var")
    print("\nlocal / global variance ratio:")
    print((gl["local"] / gl["global"]).unstack().to_string(float_format="%.1f"))
    print(f"\nwrote {csv_path}")


def write_job(path, spec, backend_name, job_id, meta, dry):
    path.write_text(json.dumps(dict(
        backend=backend_name, job_id=job_id, dry_run=dry, shots=spec["shots"], draws=spec["draws"],
        ns=spec["ns"], parameter=K, submitted_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        layouts=meta), indent=1))


def dry_run(spec):
    import qiskit_ibm_runtime.fake_provider as fp
    from qiskit_ibm_runtime import SamplerV2
    backend = getattr(fp, FAKE_BACKEND)()
    job_path, counts_path, _ = paths(spec, True)
    pubs, meta = build_pubs(backend, spec)
    write_job(job_path, spec, backend.name, None, meta, True)
    print(f"estimated QPU time on hardware: {estimated_seconds(spec):.0f} s")
    t0 = time.time()
    result = SamplerV2(mode=backend).run(pubs).result()
    print(f"simulated in {time.time() - t0:.0f}s")
    save_counts(result, spec, counts_path)
    analyze(spec, True)


def service():
    from qiskit_ibm_runtime import QiskitRuntimeService
    return QiskitRuntimeService()


def submit(spec, name=None):
    from qiskit_ibm_runtime import SamplerV2
    job_path, _, _ = paths(spec, False)
    if job_path.exists() and "--force" not in sys.argv:
        sys.exit(f"{job_path} exists (job {json.loads(job_path.read_text())['job_id']}); "
                 "use 'fetch', or pass --force to submit a new job")
    svc = service()
    est = estimated_seconds(spec)
    try:
        remaining = svc.usage()["usage_remaining_seconds"]
    except Exception:  # noqa: BLE001
        remaining = None
    print(f"estimated QPU time: {est:.0f} s; remaining: {remaining} s")
    if remaining is not None and est > HW_BUDGET_FRACTION * remaining:
        sys.exit(f"refusing: {est:.0f} s exceeds {HW_BUDGET_FRACTION:.0%} of the remaining {remaining} s")
    backend = svc.backend(name) if name else svc.least_busy(operational=True, simulator=False,
                                                            min_num_qubits=max(spec["ns"]))
    print(f"backend: {backend.name}  pending jobs: {backend.status().pending_jobs}")
    pubs, meta = build_pubs(backend, spec)
    job = SamplerV2(mode=backend).run(pubs)
    write_job(job_path, spec, backend.name, job.job_id(), meta, False)
    print(f"submitted job {job.job_id()} -> {job_path}")


def status(spec):
    info = json.loads(paths(spec, False)[0].read_text())
    print(f"job {info['job_id']} on {info['backend']}: {service().job(info['job_id']).status()}")


def fetch(spec):
    job_path, counts_path, _ = paths(spec, False)
    info = json.loads(job_path.read_text())
    job = service().job(info["job_id"])
    print(f"job {info['job_id']} on {info['backend']}: {job.status()} (waiting for result)")
    result = job.result()
    save_counts(result, spec, counts_path)
    for key, fn in (("usage_seconds", job.usage), ("metrics", job.metrics)):
        try:
            info[key] = fn()
        except Exception:  # noqa: BLE001
            pass
    job_path.write_text(json.dumps(info, indent=1, default=str))
    analyze(spec, False)


if __name__ == "__main__":
    argv = sys.argv[1:]
    set_name = "main"
    if "--set" in argv:
        i = argv.index("--set")
        set_name = argv[i + 1]
        del argv[i:i + 2]
    spec = SETS[set_name]
    cmd = argv[0] if argv else "dry-run"
    args = [a for a in argv[1:] if not a.startswith("--")]
    if cmd == "dry-run":
        dry_run(spec)
    elif cmd == "submit":
        submit(spec, args[0] if args else None)
    elif cmd == "status":
        status(spec)
    elif cmd == "fetch":
        fetch(spec)
    elif cmd == "analyze":
        analyze(spec, bool(args) and args[0] == "dry-run")
    else:
        sys.exit(__doc__)
