# Parallel pixel reads

Run `python benchmarks/parallel_fetch.py` with the installed SDK. For the baseline, run the same script against the 0.3.0 package. The baseline has no shared source limiter. Its limit column denotes serial fragments per parent, so the peak can reach four with four parents.

Measurements on a shared local CPU. One Uvicorn server, loopback HTTP, one synthetic 1024×1024 RGB uint16 DEFLATE GeoTIFF, 256×256 blocks. Client and server share an event loop. A middleware sleeps 0 or 20 ms per HTTP read to model latency. Each row follows one warm-up and times ten iterations of complete parent assembly, excluding inference. Four parents means elapsed time until all four finish. Every result was checked pixel-for-pixel with its validity mask. Peak is concurrent requests measured server-side. Small samples, sequential sweeps, shared CPU and warm caches make P95 and small differences noisy.

For one image at 20 ms added delay, default concurrency 4 reduced median time by 64% for four parts and 67% for sixteen parts relative to 0.3.0. Without added delay, sixteen parts took 104.5 ms vs 84.3 ms. Four simultaneous parents also regressed at 20 ms with a shared cap of four (245.2 vs 218.4 ms). Tune against total offered load. These numbers are not a production throughput guarantee.

## 0.3.0 baseline

~~~csv
delay_ms,parts,parents,limit,peak,median_ms,p95_ms
0,4,1,1,1,34.1,47.3
0,16,1,1,1,84.3,114.4
0,4,4,1,4,257.9,391.2
20,4,1,1,1,136.8,219.2
20,16,1,1,1,453.9,528.7
20,4,4,1,4,218.4,287.6
~~~

## 0.3.1

~~~csv
delay_ms,parts,parents,limit,peak,median_ms,p95_ms
0,4,1,1,1,24.0,74.6
0,4,1,2,2,22.5,34.4
0,4,1,4,4,27.9,33.6
0,16,1,1,1,66.8,101.1
0,16,1,2,2,83.6,114.2
0,16,1,4,4,104.5,115.5
0,16,1,8,6,104.4,191.1
0,4,4,1,1,230.0,284.9
0,4,4,2,2,168.4,232.5
0,4,4,4,4,166.3,301.9
0,4,4,8,4,176.0,298.8
20,4,1,1,1,137.0,217.7
20,4,1,2,2,75.5,88.3
20,4,1,4,4,49.1,59.5
20,16,1,1,1,477.4,584.6
20,16,1,2,2,257.1,379.0
20,16,1,4,4,150.5,234.1
20,16,1,8,8,120.2,333.4
20,4,4,1,1,493.3,690.9
20,4,4,2,2,294.4,419.9
20,4,4,4,4,245.2,344.5
20,4,4,8,8,181.4,285.1
~~~
