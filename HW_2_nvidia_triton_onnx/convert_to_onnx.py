import torch
import torch.nn as nn
from transformers import DistilBertModel
import numpy as np
import onnxruntime as ort


class ModelWrapper(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased'):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        for param in self.bert.parameters():
            param.requires_grad = False
            
        hidden_dim = self.bert.config.hidden_size
        # 768 -> 32
        self.projection = nn.Linear(hidden_dim, 32)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0, :]
        out = self.projection(cls_token)
        return out

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ModelWrapper().to(device)
    model.eval()

    # 30522 - размер словаря BERT
    dummy_input_ids = torch.randint(0, 30522, (1, 16), dtype=torch.long).to(device)
    dummy_mask = torch.ones((1, 16), dtype=torch.long).to(device)

    with torch.no_grad():
        torch_output = model(dummy_input_ids, dummy_mask).cpu().numpy()

    onnx_path = "HW_2_nvidia_triton_onnx\model.onnx"
    
    torch.onnx.export(
        model,
        (dummy_input_ids, dummy_mask),
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['INPUT_IDS', 'ATTENTION_MASK'],
        output_names=['PROJECTION_OUTPUT'],
        dynamic_axes={
            'INPUT_IDS': {0: 'batch_size', 1: 'sequence_length'},
            'ATTENTION_MASK': {0: 'batch_size', 1: 'sequence_length'},
            'PROJECTION_OUTPUT': {0: 'batch_size'}
        },
        # dynamo=True 
    )
    
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    ort_session = ort.InferenceSession(onnx_path, providers=providers)

    ort_inputs = {
        'INPUT_IDS': dummy_input_ids.cpu().numpy(),
        'ATTENTION_MASK': dummy_mask.cpu().numpy()
    }

    ort_outs = ort_session.run(None, ort_inputs)
    onnx_output = ort_outs[0]

    mse = np.mean((torch_output - onnx_output)**2)
    max_diff = np.max(np.abs(torch_output - onnx_output))

    print(f"MSE Error: {mse}")
    print(f"Max Absolute Error: {max_diff}")

    if max_diff < 1e-4:
        print("Outputs match closely. Success!")
    else:
        print("WARNING: Outputs diverge!")

if __name__ == "__main__":
    main()