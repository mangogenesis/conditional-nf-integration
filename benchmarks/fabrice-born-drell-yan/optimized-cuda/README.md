# Optimized CNF on the Born Drell–Yan benchmark

This standalone benchmark adapts Fabrice Le Goff's [Born benchmark](https://github.com/flg/cnf-born-benchmark). It trains fresh proposals from the specified seeds. It compares the fused CUDA spline path and cached CNF audits with one-pass MadNIS.

Use a Python 3.12 environment with CUDA-enabled PyTorch, Triton, and MadNIS 2.0.0. The original run used Python 3.12.13 and PyTorch 2.16.0+cu132. A matching Python development header may be needed to build the Triton launcher. Use a writable Triton cache directory.

From this directory, with that environment active, run:

    export PYTHONPATH="$PWD:$PWD/experiments"
    export OPT="$PWD/optimized.py" NF_MODE=graph
    mkdir -p results
    for seed in 9073 9074 9075; do
      python bench_cache.py experiments/benchmark_analytic_drell_yan.py 512 "$seed" > "results/audit-$seed.json"
      for first in nf madnis; do
        python matched.py experiments/benchmark_analytic_drell_yan.py 512 "$seed" "$first" > "results/train-$seed-$first.json"
      done
    done

Each fit uses 51,200 training evaluations. Every audit uses 40,960 fresh evaluations. The audit driver checks pointwise agreement on shared inputs before timing. Its cached timings exclude the separately reported one-time cache construction. The two training orders are run in fresh processes. The included CSV is the L40S reference. The RTX 5000 Ada is the requested independent check.

## Cached CNF and one-pass MadNIS

Both audits draw from a mixture of the trained flow and a uniform proposal. Each importance weight uses the density of the full mixture at the sampled point.

- **Cached CNF** precomputes the cubic spline coefficients that depend only on the frozen model and its fixed channel. The audit reuses those coefficients in GPU memory and computes the sample-dependent coefficients as needed. It also keeps mixture selection and weighting on the GPU. The audit timer excludes the one-time cache build, reported separately as `setup_seconds`. The build took about 2.9 ms on the L40S.
- **One-pass MadNIS** calls `sample(..., return_log_prob=True)` to get the flow sample and its log density together. That saves a separate flow-density call for points drawn from the flow. Points drawn from the uniform component still need a flow-density evaluation to compute the full mixture density.

## Extract results from the JSON

- **Warm training time** is `warm.nf` or `warm.madnis` in the two `train-SEED-*.json` files. Take the median across the two training orders for that seed. For cold training, take `initial.nf` from the NF-first file and `initial.madnis` from the MadNIS-first file.
- **Audit time and estimator variance** are `seconds` and `variance` under `audits["40960"]` in `audit-SEED.json`. Compare `original` and `cached` on the same fitted CNF. Use `madnis` as the one-pass reference. Convert seconds to milliseconds by multiplying by 1,000.
- **Cache setup time** is the top-level `setup_seconds`. Add it once to the elapsed time for a frozen CNF used across several audits.

The CNF architecture, cubic transform, training objective, and estimator are shared with the baseline. The implementation fuses the inverse and backward operations, replays fixed-shape training updates with CUDA graphs, and reuses frozen spline coefficients during audits. Floating-point differences can change fitted parameters slightly.

The [double-budget results](double-budget-results.md) report the sequential five-seed L40S replication. The [MadNIS 1.0.0 CUDA evidence](madnis-1-cuda-evidence.md) includes observed device placement and a runnable check.

## MadNIS 1.0.0 timing correction

A same-session L40S rerun reproduced the MadNIS 1.0.0 estimates and reported standard errors exactly for seeds 9073–9075. Training took 0.769–0.772 s in that rerun. The earlier 12.34–12.52 s timings did not reproduce. GPU contention is a possible explanation, and GPU load was not recorded for the earlier runs.
