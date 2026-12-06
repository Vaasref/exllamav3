"""Time batch-one EXL3 mul1 projections and a streaming control on the RX 7900 XTX.

Run with python tests/tools/bench_exl3_decode_bandwidth.py --device cuda:0.
Repeat --shape K N BITS to measure other projections. Weight GB/s counts the packed
trellis once per call. Latency includes both Hadamard transforms. The streaming
control counts one read and one write per element. Both rates use decimal GB.
"""

import argparse
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exllamav3.ext import exllamav3_ext as ext


def time_ring(operation, count):
    # Allocate any dispatch scratch before capture. Timing a replay keeps Python
    # submission overhead out of the intervals between these short launches.
    operation(0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(count):
            operation(i)

    start = torch.cuda.Event(enable_timing = True)
    end = torch.cuda.Event(enable_timing = True)

    def elapsed(replays):
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    replays = max(1, round(10 / elapsed(1)))  # about 10 ms per sample
    elapsed(replays)
    return median(elapsed(replays) for _ in range(7)) * 1000 / (replays * count)


def streaming(device):
    x = torch.randn(128 * 1024**2, device = device)
    y = torch.empty_like(x)
    us = time_ring(lambda _: torch.neg(x, out = y), 1)
    return (x.nbytes + y.nbytes) / (us * 1000)


def projection(k, n, bits, device):
    weight_bytes = k * n * bits // 8
    # Aim for twice the XTX's 96 MiB Infinity Cache. Cap graph size for tiny
    # custom projections and report the resulting working set alongside the rate.
    count = min(1024, (192 * 1024**2 + weight_bytes - 1) // weight_bytes)
    weights = torch.randint(-32768, 32768, (count, k // 16, n // 16, 16 * bits),
                            dtype = torch.int16, device = device).unbind()
    a = torch.randn(1, k, dtype = torch.half, device = device)
    a_had = torch.empty_like(a)
    c = torch.empty(1, n, dtype = torch.half, device = device)
    suh = torch.ones_like(a[0])
    svh = torch.ones_like(c[0])

    def run(i):
        ext.exl3_gemm(a, weights[i], c, suh, a_had, svh, 0, False, True, 0)

    us = time_ring(run, count)
    print(f"{k:7d} {n:7d} {bits:4d} {count * weight_bytes / 1024**2:9.1f}"
          f" {us:9.2f} {weight_bytes / (us * 1000):12.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--device", default = "cuda:0")
    parser.add_argument("--shape", nargs = 3, type = int, action = "append", metavar = ("K", "N", "BITS"))
    args = parser.parse_args()
    shapes = args.shape or [(1024, 1024, 8), (2048, 512, 4), (2048, 512, 8),
                            (1024, 3072, 8), (4096, 4096, 4), (1024, 151936, 8)]
    for k, n, bits in shapes:
        if min(k, n) <= 0 or k % 128 or n % 128 or not 1 <= bits <= 8:
            parser.error("K and N must be positive multiples of 128, BITS must be 1 through 8")

    with torch.cuda.device(args.device), torch.inference_mode():
        torch.manual_seed(738)
        print(f"{torch.cuda.get_device_name()}  streaming read + write {streaming(args.device):.1f} GB/s")
        print("      K       N bits  pool MiB        us  weight GB/s")
        for shape in shapes:
            projection(*shape, args.device)
