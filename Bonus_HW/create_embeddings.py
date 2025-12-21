import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2', device='cuda')
dim = 384

texts = [f"This is a dummy sentence number {i}" for i in range(100000)]

print("Encoding 100k embeddings...")
embeddings = model.encode(texts, batch_size=128, show_progress_bar=True)
embeddings = embeddings.astype('float32')

index = faiss.IndexFlatL2(dim)
index.add(embeddings)

faiss.write_index(index, "index.faiss")