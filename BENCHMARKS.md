# Benchmark design

## Two comparisons answer different questions

**Can we speed up decode at fixed concurrency?** The in-engine baseline uses a dense BF16 KV cache and exact attention. Both configurations run the same model, prefill path and scheduler. At a batch limit of two and 0.5 requests/s, throughput increased from 63.96 to 96.13 output tokens/s, a 50% gain.

**Can we serve more of the same workload on one GPU?** Compare DeftLoop at six slots with vLLM 0.15.0 at three slots. This includes scheduling, batching and memory capacity. The difference in maximum concurrency matters when interpreting the result.

| Offered load | DeftLoop, limit 6 | vLLM, limit 3 | Relative gain |
|---|---:|---:|---:|
| 0.3 requests/s | 79.10 tokens/s | 70.04 tokens/s | 12.9% |
| 0.5 requests/s | 118.93 tokens/s | 73.42 tokens/s | 62.0% |

At the lighter load, the final request arrives about 98.6 seconds after the clock starts. Even an infinitely fast decoder would have to wait for it. Under heavier load, all 32 requests arrive in the first 60 seconds, and the time spent draining the queue matters more.

## Protocol

- Hardware and model were one NVIDIA H100 80 GB and Ouro-1.4B.
- Each arrival rate used a fixed stream of 32 prompts with lengths drawn from 16,384–32,768 tokens. Both engines generated 256 output tokens per request, totaling 8,192.
- A seeded generator produced the prompt lengths, source offsets and Poisson arrival schedule. The exported traces omit prompts, generated text and token IDs.
- After warmup, the wall clock ran from the start of the schedule through the last completion. Idle time counted. The result describes these traces and configurations. It does not estimate variability across new schedules or different GPUs.

### Recompute the headline

At 0.5 requests/s, divide 8,192 output tokens by 68.88 seconds for DeftLoop and 111.58 seconds for vLLM. Equal token counts make the throughput gain equal to `111.58 / 68.88 - 1`, or 62.0%.

[requests.csv](data/requests.csv) has one row per request per run. The tuple of arrival rate, engine and batch limit identifies a run. The request index identifies a prompt within that run. Timestamps measure seconds since the start of the schedule. Elapsed times are rounded to hundredths and individual timestamps to milliseconds, so recomputed rates can differ from the recorded rates by 0.01 tokens/s. [analyze.py](analyze.py) verifies the schedules and recomputes the two comparisons.

## Where throughput is only part of the story

In a separate short-prompt sweep (0.5K–3K), the engine reached 82–87% of vLLM’s throughput. Prefill accounted for more of that workload. The 32K single-sequence measurement in the README times one decode step and excludes queueing and prefill.

The project also evaluated generated answers against exact attention. The differences below are percentage points. Each interval includes zero, leaving both modest gains and modest losses plausible.

| Task | Accuracy change | Interval |
|---|---:|---:|
| MATH-500 | +1.0 | −1.8 to +3.8 |
| GSM8K | −0.1 | −1.1 to +1.0 |

The request traces support the serving results. The decode microbenchmark and answer-quality evaluations were separate experiments and are summarized here for context.
