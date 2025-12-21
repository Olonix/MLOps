import torch
from thop import profile
from convert_to_onnx import ModelWrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ModelWrapper().to(device)
model.eval()

# 30522 - размер словаря BERT
dummy_input_ids = torch.randint(0, 30522, (1, 16), dtype=torch.long).to(device)
dummy_mask = torch.ones((1, 16), dtype=torch.long).to(device)

macs, params = profile(model, inputs=(dummy_input_ids, dummy_mask), verbose=False)
flops = 2 * macs # 1 MAC = 2 FLOPs (умножение + сложение)
print(f"FLOPs: {flops}")