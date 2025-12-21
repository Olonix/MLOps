import tritonclient.http as httpclient
import numpy as np

def test_ensemble():
    client = httpclient.InferenceServerClient(url="localhost:8000")
    
    text_data = np.array(["Hello world", "Triton is my love"], dtype=object)
    text_data = text_data.reshape(-1, 1) 
    
    inputs = [
        httpclient.InferInput("TEXT", text_data.shape, "BYTES")
    ]
    inputs[0].set_data_from_numpy(text_data)
    
    outputs = [
        httpclient.InferRequestedOutput("PROBS")
    ]
    
    res = client.infer("ensemble_model", inputs, outputs=outputs)
    print("Response shape:", res.as_numpy("PROBS").shape)
    print("Response data:", res.as_numpy("PROBS"))

if __name__ == "__main__":
    test_ensemble()