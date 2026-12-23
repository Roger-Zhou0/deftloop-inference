# DeftLoop

**Long-context inference for looped transformers** · PyTorch, CUDA, CuPy

DeftLoop served **118.93 output tokens/s** on a single 80 GB H100, **62% more than vLLM** on the same stream of long prompts. At a lower arrival rate the advantage fell to 13%. Both runs used [Ouro-1.4B](https://huggingface.co/ByteDance/Ouro-1.4B) with no retraining.

![Completed requests versus elapsed time for DeftLoop and vLLM at two arrival rates](figures/serving.svg)

[Inspect the request traces](data/requests.csv) · [Recompute the results](analyze.py) · [Read the benchmark design](BENCHMARKS.md)

## Why looping changes inference

Ouro runs the same block of layers four times for each new token. The weights are shared, but each pass produces different keys and values. Long prompts therefore leave the GPU with four histories to store and read.

I built a decoding engine that compresses these histories and uses the current query to choose which blocks to read in detail. A summary keeps the remaining blocks in the attention calculation. The final pass can reuse the previous pass’s selection, saving another scan.

## What changed on the GPU

**Less work per token.** At 32K context and batch size one, a decode step took 10.9 ms with DeftLoop versus 17.4 ms with exact attention in the same engine. Both used CUDA graphs.

**More room for concurrent requests.** At 0.5 requests/s, DeftLoop handled the workload with a batch limit of six. With the same limit, the exact-attention version ran out of GPU memory. The vLLM comparison used a limit of three.

| Serving configuration | Batch limit | Seconds for 32 requests | Output tokens/s |
|:---|---:|---:|---:|
| Exact attention in the same engine | 2 | 128.09 | 63.96 |
| DeftLoop | 2 | 85.22 | 96.13 |
| vLLM 0.15 | 3 | 111.58 | 73.42 |
| **DeftLoop** | **6** | **68.88** | **118.93** |

The equal-batch comparison isolates the cache and attention changes. The vLLM comparison measures the complete serving systems, including how many requests each one can keep in flight.

## How far the result carries

The largest gain came from 16K–32K-token prompts. In a separate short-prompt benchmark, vLLM was faster. Separate quality checks on MATH-500 and GSM8K showed small differences from exact attention, with confidence intervals spanning zero. [Benchmark details and limitations](BENCHMARKS.md) cover the conditions for each result.

## Check the numbers locally

Run the following from this directory with Python 3.9 or later. The script uses the standard library and runs on CPU.

```bash
python3 analyze.py
```

The script checks that request lengths, arrival times and output counts match across engines before it calculates throughput. The repository contains timing traces and analysis. The inference engine is maintained separately.

*Yuang (Roger) Zhou · University of Illinois Urbana-Champaign · CS 498 Machine Learning Systems · Fall 2026 team project*
