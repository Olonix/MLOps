import triton_python_backend_utils as pb_utils
import numpy as np
from transformers import DistilBertTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    def execute(self, requests):
        responses = []
        for request in requests:
            in_tensor = pb_utils.get_input_tensor_by_name(request, "TEXT_INPUT")
            
            input_text_batch = [x.decode('utf-8') for x in in_tensor.as_numpy().flatten()]

            encoded = self.tokenizer(
                input_text_batch, 
                padding=True, 
                truncation=True, 
                max_length=128, 
                return_tensors="np"
            )
            
            input_ids = encoded['input_ids'].astype(np.int64)
            attention_mask = encoded['attention_mask'].astype(np.int64)

            out_tensor_ids = pb_utils.Tensor("INPUT_IDS", input_ids)
            out_tensor_mask = pb_utils.Tensor("ATTENTION_MASK", attention_mask)

            inference_response = pb_utils.InferenceResponse(
                output_tensors=[out_tensor_ids, out_tensor_mask]
            )
            responses.append(inference_response)
        
        return responses

    def finalize(self):
        print('Cleaning up...')