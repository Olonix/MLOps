import time
import numpy as np
import tritonclient.http as httpclient
import threading

URL = "localhost:8000"
MODEL_NAME = "ensemble_model"
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16, 32]
REQUESTS_PER_THREAD = 50

def run_inference(client, data):
    inputs = [httpclient.InferInput("TEXT", data.shape, "BYTES")]
    inputs[0].set_data_from_numpy(data)
    client.infer(MODEL_NAME, inputs)

def worker(errors, latencies):
    client = httpclient.InferenceServerClient(url=URL)
    text_data = np.array(["benchmark testing"], dtype=object).reshape(-1, 1)
    
    for _ in range(REQUESTS_PER_THREAD):
        start = time.time()
        try:
            run_inference(client, text_data)
            latencies.append(time.time() - start)
        except Exception as e:
            errors.append(e)

print(f"Benchmarking results")
print("-" * 55)
print(f"{'Concurrency':<12} | {'Throughput (req/sec)':<20} | {'Avg Latency (ms)':<15}")
print("-" * 55)

for concurrency in CONCURRENCY_LEVELS:
    threads = []
    latencies = []
    errors = []
    
    start_time = time.time()
    
    for _ in range(concurrency):
        t = threading.Thread(target=worker, args=(errors, latencies))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    total_time = time.time() - start_time
    total_requests = concurrency * REQUESTS_PER_THREAD
    
    if errors:
        print(f"Errors occurred: {errors[0]}")
        continue

    throughput = total_requests / total_time
    avg_latency_ms = (sum(latencies) / len(latencies)) * 1000
    
    print(f"{concurrency:<12} | {throughput:<20f} | {avg_latency_ms:<15f}")