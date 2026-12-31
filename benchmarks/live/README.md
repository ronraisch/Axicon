# Fleet fault drill

Use the [disposable loopback Loki setup](../history/README.md). Once Loki is ready, run `python benchmarks/live/load.py` instead of the history test. Use an editable install, OpenSSL and Linux loopback with ports 8710 and 8443 available. The harness creates an ephemeral test certificate and replaces DNS discovery with three loopback addresses. It runs three independent workers with TLS, real GeoTIFF reads and CPU inference. A local forwarder sends event logs to Loki. No cluster or GPU is required.

[Measured timeline](results.json) with 12 concurrent client loops and 35 ms think time per client, on a shared host. 11,776 requests in 63.83 seconds, including 344 deliberate validation failures. This measures detection under traffic, not peak throughput.

|Elapsed seconds|Observation|
|---:|---|
|8.42|Clean baseline. Start adding 120 ms to each pixel read on replica 1 and sending a wrong version from one client on replica 2.|
|10.49|First latency alert on replica 1.|
|12.58|Both problems visible.|
|23.08|P95 of 133.6 ms vs 17.1 ms on peers. Replica 2 has 19.7% failures. End injection.|
|53.30|Both alerts clear after window rollover.|
|After load|Terminate replica 1. Two live peers report partial coverage. All three remain in Loki history.|

During this run Chromium selected a failed request on replica 2, opened the same ID in Loki and returned to the live window. The UI check was separate from the Python harness. The fixture writes aggregate results and a snapshot under build/live. Snapshot timings depend on machine load. The test does not exercise service CA injection, cluster DNS, NetworkPolicy, production log forwarding or route authentication.
