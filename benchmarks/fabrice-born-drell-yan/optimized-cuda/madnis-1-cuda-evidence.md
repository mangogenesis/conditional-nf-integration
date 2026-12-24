# CUDA execution in MadNIS 1.0.0

The Born Drell–Yan benchmark called the standalone Python package directly. It constructed `madnis.integrator.Integrator` with the analytic integrand and an explicit CUDA device, trained the flow, and passed the CUDA device again when calling `flow.sample`. The benchmark then evaluated `flow.log_prob` on the generated points.

## Observed on the BNL L40S

The archived package reported MadNIS **1.0.0** on Python **3.9.25** and PyTorch **2.8.0+cu128**. The archived build included Python 3.9 annotation compatibility edits. A one-update check printed the following device placements:

```text
training inputs ['cuda:0'] model cuda:0 samples cuda:0 log_prob cuda:0
```

All three archived full benchmark outputs also reported `cuda` and `NVIDIA L40S`. This evidence covers the standalone analytic integrand and flow path. It does not establish when GPU support was added to a particular MadGraph workflow.

## Reproduce the device check

Activate a CUDA-enabled Python environment with MadNIS 1.0.0. From the directory containing this file, run the check below. To use a vendor directory such as the one used on BNL, prepend it to `PYTHONPATH`.

```bash
PYTHONPATH="$PWD:$PWD/experiments" python verify_madnis_1_cuda.py
```

The script checks package version, trains one batch, samples 32 points, and asserts that training inputs, flow parameters, samples, and log densities are on CUDA. It is a reproduction of the device check, rather than a timing benchmark.

## Timing correction

For seeds 9073–9075, the same-budget MadNIS 1.0.0 rerun reproduced the archived estimates and standard errors exactly. Training was 0.769–0.772 s in the rerun. The earlier 12.34–12.52 s elapsed times did not reproduce. Overlapping GPU jobs are one possible explanation. GPU load was not logged during the earlier run, so the cause remains unverified. See the [per-seed rerun CSV](per-seed.csv) and [double-budget results](double-budget-results.md).
