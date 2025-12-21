import triton_python_backend_utils as pb_utils
import faiss
import os
import numpy as np

class TritonPythonModel:
    def initialize(self, args):
        model_dir = os.path.join(args['model_repository'], args['model_version'])
        index_path = os.path.join(model_dir, "index.faiss")
        self.index = faiss.read_index(index_path)
        self.top_k = 10

    def execute(self, requests):
        responses = []
        for request in requests:
            in_tensor = pb_utils.get_input_tensor_by_name(request, "EMBEDDING")
            embeddings = in_tensor.as_numpy()

            distances, indices = self.index.search(embeddings, self.top_k)

            out_tensor = pb_utils.Tensor("NEIGHBOR_IDS", indices.astype(np.int64))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out_tensor]))
        
        return responses