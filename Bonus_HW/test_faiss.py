import tritonclient.http as httpclient
from sentence_transformers import SentenceTransformer

def test_faiss_triton():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    client = httpclient.InferenceServerClient(url="localhost:8000")

    # Выбираем несколько случайных индексов для теста
    test_indices = [42, 999, 50000, 99999]
    
    for idx in test_indices:
        text = f"This is a dummy sentence number {idx}"
        embedding = model.encode([text]).astype('float32')

        inputs = [httpclient.InferInput("EMBEDDING", embedding.shape, "FP32")]
        inputs[0].set_data_from_numpy(embedding)

        results = client.infer(model_name="faiss_search", inputs=inputs)
        neighbor_ids = results.as_numpy("NEIGHBOR_IDS")[0]

        top_1_neighbor = neighbor_ids[0]
        print(f"Target Index: {idx} | Found Index: {top_1_neighbor} | Match: {idx == top_1_neighbor}")
        
        assert idx == top_1_neighbor, f"Error: expected {idx}, but got {top_1_neighbor}"

    print("\nAll tests passed!")

if __name__ == "__main__":
    test_faiss_triton()