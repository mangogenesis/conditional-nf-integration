# L40S double-budget benchmark protocol

The workload is Fabrice's two-dimensional analytic Born Drell–Yan benchmark. Each fit uses 200 updates at training batch 512, for 102,400 integrand evaluations. Each audit uses 81,920 fresh points. The new training seeds are 12101 through 12105. Audits use the benchmark's seed offsets for the CNF and MadNIS paths.

## Comparisons and timing boundaries

| Comparison | Variants | Held fixed |
|---|---|---|
| Environment check | Original benchmark on Python 3.9.25, PyTorch 2.8.0+cu128, MadNIS 1.0.0 versus Python 3.12.13, PyTorch 2.16.0+cu132, MadNIS 2.0.0 | GPU model, integrand, benchmark driver, seeds, training budget, and 20 audit batches of 4,096 points |
| Warm CNF training | Original eager cubic CNF versus fused cubic inverse/backward with CUDA graph replay on Python 3.12 | Architecture, objective, initialization seed, 200 timed updates, batch size, and integrand. Both paths get an untimed five-update fit, then each timed fit starts from a fresh model with its RNG reset. Timed order alternates by seed. |
| Order-balanced training | Optimized CNF versus MadNIS 2.0 on Python 3.12 | Each seed runs both first-method orders in separate processes. Cold training is the first timed fit after common target setup. Warm training is a new fit after both methods have trained once, with the fit order reversed. |
| Frozen audit | Uncached forward CNF, cached CNF, and one-pass MadNIS 2.0 | The CNF audit paths share the same fitted model. All methods use 81,920 points with one 81,920-point batch as the primary comparison. The driver also tests smaller matched batches. |

Training wall time includes model and optimizer construction, integrand calls, and updates. Optimized training includes graph capture and replay. CUDA is synchronized at timing boundaries. Benchmark setup and Python process launch precede the timer. For warm CNF, the untimed fits are outside the 102,400-evaluation timed budget.

Audit wall time includes generating points, evaluating the proposal and integrand, forming the weights, and reducing them to summary statistics. Warm-up is outside the timer. The cached CNF reports cache construction separately. The driver rotates audit order over three timed repetitions and reports their median for each seed. Timing repetitions use the same seed and do not supply additional independent statistical replicates.

## Statistic

Let the target be f, the integrable control variate be h, and its known integral be H. The proposal on the unit square is q = 0.65 q_flow + 0.35 q_uniform. For N independent audit points drawn from q, the estimate is H plus the sample mean of (f − h)/q. Reported estimator variance is the sample variance of those residual weights divided by N, equivalently the squared standard error. It is an estimate within each run. Variation of the cross-section estimates across the five training seeds is a separate statistic.

Publish per-seed timings and variances, with the five-seed median and range. The environment comparison changes the entire recorded software stack. It does not isolate Python or the MadNIS version. The frozen-CNF audit comparison measures the combined effect of spline caching and GPU mixture bookkeeping. The larger experiment tests seed and budget sensitivity on the L40S. The RTX 5000 Ada remains an independent hardware check.

## Results

The benchmark commands ran one at a time on the BNL L40S. GPU occupancy was spot-checked. The device was shared infrastructure, so exclusive access was not verified. The raw logs are retained in BNL scratch.

| Measurement | Original or uncached CNF | Optimized or cached CNF | MadNIS 2.0 |
|---|---:|---:|---:|
| Warm training (s), medians | 7.679 | 0.458 | 1.513 |
| Frozen single-batch audit (ms), medians | 11.170 | 5.077 | 5.397 |
| Frozen single-batch estimator variance (×10⁻²⁰ GeV⁻⁴), medians | 2.258 | 2.256 | 2.253 |

Original and optimized CNF warm-training times are from the direct paired ablation. MadNIS warm training is from the separate order-balanced CNF–MadNIS comparison, where optimized CNF took 0.457 s warm. In that comparison, cold training was 1.587 s for CNF and 2.374 s for MadNIS. Audit times exclude the 2.825 ms median one-time cache build.

The uncached-to-cached audit variance change was at most 0.406% in the five paired seeds. At this budget, cached CNF was about 6% faster than one-pass MadNIS before cache setup and was faster on all five seeds. In the original-driver environment check, MadNIS 1.0.0 and 2.0.0 training medians were 1.493 s and 1.570 s. Their paired cross-section estimates differed by at most 4.24 × 10⁻²¹ GeV⁻². These doubled-budget times are a different workload from the original 12.4 s observation. The prior matched-budget rerun gave 0.77 s, and the cause of the original timing discrepancy remains unverified.
