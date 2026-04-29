import torch
from thop import profile, clever_format
from model import Ours_ResUNetPlusPlus


def calculate_model_complexity():
    model = Ours_ResUNetPlusPlus(num_classes=1)
    model.eval()


    input_shape = (1, 3, 512, 512)
    dummy_input = torch.randn(input_shape)

    print(f" {input_shape} ...")


    macs, params = profile(model, inputs=(dummy_input, ), verbose=False)

    macs_formatted, params_formatted = clever_format([macs, params], "%.2f")

    print("-" * 30)
    print(f"Params: {params_formatted}")
    print(f"MACs: {macs_formatted}")
    print("-" * 30)

if __name__ == '__main__':
    calculate_model_complexity()