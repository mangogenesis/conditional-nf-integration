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

## MadNIS 1.0.0 timing correction

A same-session L40S rerun reproduced the MadNIS 1.0.0 estimates and reported standard errors exactly for seeds 9073–9075. Training took 0.769–0.772 s in that rerun. The earlier 12.34–12.52 s timings did not reproduce. GPU contention is a possible explanation, and GPU load was not recorded for the earlier runs.
