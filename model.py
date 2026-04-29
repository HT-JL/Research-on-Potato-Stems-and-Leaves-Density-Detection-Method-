import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class GAM_Attention(nn.Module):
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1).view(b, c))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1).view(b, c))
        attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.aspp1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.aspp2 = nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False)
        self.aspp3 = nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False)
        self.aspp4 = nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False)
        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
        )
        self.conv_out = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.aspp1(x)
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        x5 = self.global_avg_pool(x)
        x5 = F.interpolate(x5, size=x.shape[2:], mode='bilinear', align_corners=True)
        out = torch.cat([x1, x2, x3, x4, x5], dim=1)
        return self.conv_out(out)

class GatedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.feature_conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        feature = self.feature_conv(x)
        gate = self.gate_conv(x)
        out = feature * gate
        return self.relu(self.bn(out))

class EdgeModule(nn.Module):
    def __init__(self, in_channels=64, mid_channels=64):
        super().__init__()
        self.gcl1 = GatedConv2d(in_channels, mid_channels)
        self.res1 = ConvBlock(mid_channels, mid_channels)

        self.gcl2 = GatedConv2d(mid_channels, mid_channels)
        self.res2 = ConvBlock(mid_channels, mid_channels)

        self.gcl3 = GatedConv2d(mid_channels, mid_channels)
        self.res3 = ConvBlock(mid_channels, mid_channels)

        self.gcl4 = GatedConv2d(mid_channels, mid_channels)
        self.final_conv = nn.Conv2d(mid_channels, mid_channels, kernel_size=1)

    def forward(self, x):
        x = self.gcl1(x)
        x = x + self.res1(x)
        x = self.gcl2(x)
        x = x + self.res2(x)
        x = self.gcl3(x)
        x = x + self.res3(x)
        x = self.gcl4(x)
        return self.final_conv(x)

class Ours_ResUNetPlusPlus(nn.Module):
    def __init__(self, num_classes=1, deep_supervision=False):
        super().__init__()
        self.deep_supervision = deep_supervision
        filters = [64, 256, 512, 1024, 2048]

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.stage0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.stage1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.stage2 = resnet.layer2
        self.stage3 = resnet.layer3
        self.stage4 = resnet.layer4

        self.aspp = ASPP(filters[4], filters[3])

        self.edge_branch = EdgeModule(in_channels=filters[0], mid_channels=64)

        f = [64, 128, 256, 512, 1024]

        self.up_c1 = nn.Conv2d(filters[1], f[1], 1)
        self.up_c2 = nn.Conv2d(filters[2], f[2], 1)
        self.up_c3 = nn.Conv2d(filters[3], f[3], 1)

        self.conv0_1 = ConvBlock(f[0] + f[1], f[0])
        self.conv1_1 = ConvBlock(f[1] + f[2], f[1])
        self.conv2_1 = ConvBlock(f[2] + f[3], f[2])
        self.conv3_1 = ConvBlock(f[3] + f[4], f[3])

        self.conv0_2 = ConvBlock(f[0] * 2 + f[1], f[0])
        self.conv1_2 = ConvBlock(f[1] * 2 + f[2], f[1])
        self.conv2_2 = ConvBlock(f[2] * 2 + f[3], f[2])

        self.conv0_3 = ConvBlock(f[0] * 3 + f[1], f[0])
        self.conv1_3 = ConvBlock(f[1] * 3 + f[2], f[1])

        self.conv0_4 = ConvBlock(f[0] * 4 + f[1], f[0])

        self.multi_scale_concat_channels = f[0] * 4 + 64

        self.gam = GAM_Attention(self.multi_scale_concat_channels)

        self.final_conv = nn.Conv2d(self.multi_scale_concat_channels, num_classes, kernel_size=1)

    def forward(self, x):
        x0_0 = self.stage0(x)
        x1_0_raw = self.stage1(x0_0)
        x2_0_raw = self.stage2(x1_0_raw)
        x3_0_raw = self.stage3(x2_0_raw)
        x4_0_raw = self.stage4(x3_0_raw)

        x1_0 = self.up_c1(x1_0_raw)
        x2_0 = self.up_c2(x2_0_raw)
        x3_0 = self.up_c3(x3_0_raw)

        x4_0 = self.aspp(x4_0_raw)

        edge_feat = self.edge_branch(x0_0)

        def upsample(tensor, target_tensor):
            return F.interpolate(tensor, size=target_tensor.shape[2:], mode='bilinear', align_corners=True)

        x0_1 = self.conv0_1(torch.cat([x0_0, upsample(x1_0, x0_0)], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0, upsample(x2_0, x1_0)], 1))
        x2_1 = self.conv2_1(torch.cat([x2_0, upsample(x3_0, x2_0)], 1))
        x3_1 = self.conv3_1(torch.cat([x3_0, upsample(x4_0, x3_0)], 1))

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, upsample(x1_1, x0_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, upsample(x2_1, x1_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, upsample(x3_1, x2_0)], 1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, upsample(x1_2, x0_0)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, upsample(x2_2, x1_0)], 1))

        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, upsample(x1_3, x0_0)], 1))

        out_concat = torch.cat([x0_1, x0_2, x0_3, x0_4, edge_feat], dim=1)

        out_attn = self.gam(out_concat)

        output = self.final_conv(out_attn)
        output = F.interpolate(output, size=x.shape[2:], mode='bilinear', align_corners=True)

        return torch.sigmoid(output)

if __name__ == '__main__':
    model = Ours_ResUNetPlusPlus(num_classes=1)

    dummy_input = torch.randn(2, 3, 256, 256)

    print("")
    output = model(dummy_input)

    print(f"output size: {dummy_input.shape}")
    print(f"output size: {output.shape}")
    print("success!")