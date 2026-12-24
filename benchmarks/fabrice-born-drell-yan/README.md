# Fabrice’s LO Drell–Yan benchmark on BNL

**Timing update.** The table below records the original run. The MadNIS 1.0.0 estimates and standard errors reproduced exactly, while the 12.4 s training median did not. The same-budget rerun took about 0.77 s. See the [CUDA evidence and verification script](optimized-cuda/madnis-1-cuda-evidence.md) and [updated results](optimized-cuda/README.md).

The three-seed run used an NVIDIA L40S, PyTorch 2.8.0+cu128, and MadNIS 1.0.0. The train batch was 512 for 100 steps. Each audit used ten batches of 4,096 points. Both NF paths shared a fit. All three audits used GPU warm-up and synchronized timing.

Apply the patch from the root of Fabrice’s `flg/cnf-born-benchmark` checkout. Use a Python environment supported by MadNIS 1.0.0 with CUDA-enabled PyTorch.

```bash
git apply /path/to/forward-audit.patch
for seed in 9073 9074 9075; do
  PYTHONPATH="$PWD" python experiments/benchmark_analytic_drell_yan.py \
    --device cuda --steps 100 --batch 512 --replicas 10 --points 4096 \
    --epsilon 0.35 --alpha 0.05 --seed "$seed" > "l40s-$seed.json"
done
```

| Method | Median training (s) | Median audit (s) | Median total (s) | Median estimated variance |
| --- | ---: | ---: | ---: | ---: |
| Original NF | 5.92 | 0.662 | 6.58 | 4.59e-20 |
| Forward NF | 5.92 | 0.703 | 6.62 | 4.59e-20 |
| MadNIS | 12.40 | 1.088 | 13.43 | 4.49e-20 |

The BNL run used scratch-only annotation compatibility edits for MadNIS under Python 3.9. Fabrice’s exact invocation and software versions are unconfirmed.
