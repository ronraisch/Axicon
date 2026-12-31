# Three-replica history check

This is an isolated local test. Start an empty disposable Grafana Loki 3.5.0 instance using the supplied config, with HTTP and gRPC restricted to loopback. Run from an Axicon development environment. Do not reuse a populated Loki instance. The test writes sample streams directly to the disposable store.

~~~sh
dir=$(mktemp -d)
sed "s@/tmp/axicon-history@$dir@g" benchmarks/history/loki.yaml > "$dir/config.yml"
loki -config.file="$dir/config.yml" -server.http-listen-address=127.0.0.1 -server.grpc-listen-address=127.0.0.1 &
loki_pid=$!
trap 'kill "$loki_pid"' EXIT
until curl -fsS http://127.0.0.1:3100/ready; do sleep 1; done
python benchmarks/history/replicas.py
~~~

The harness launches three separate loopback FastAPI worker processes on ports 8710–8712, synchronizes the clients and asserts that the execution intervals overlap. It records their real stdout. It stops two workers, then plays the events into Loki with simulated OpenShift labels and timestamps spread over a 15-minute window. The surviving worker executes LogQL queries. The time distribution is synthetic and does not measure sustained throughput. No OpenShift API, cluster log forwarder, service account authorization or platform CA is exercised.

| Replica | Completed | Failed validation |
|---|---:|---:|
| 0 | 114 | 0 |
| 1 | 77 | 10 |
| 2 | 65 | 0 |

Verified 266 distinct request IDs across all pages, a narrower interval, the failed subset on a stopped replica, and exact ID search. Only the example image worker was tested across replicas.
