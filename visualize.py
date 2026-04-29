import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from model import Ours_ResUNetPlusPlus

MODEL_WEIGHTS = 'best_model.pth'
TEST_IMAGE = 'image.png'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

activation_maps = {}


def get_activation(name):
    def hook(model, input, output):
        activation_maps[name] = output.detach().cpu()

    return hook


print("loading...")
model = Ours_ResUNetPlusPlus(num_classes=1).to(DEVICE)
model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
model.eval()

model.aspp.register_forward_hook(get_activation('ASPP'))
model.edge_branch.register_forward_hook(get_activation('EDGE'))
model.gam.register_forward_hook(get_activation('GAM'))

original_img = cv2.imread(TEST_IMAGE)
original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
h, w = original_img_rgb.shape[:2]

img_resized = cv2.resize(original_img_rgb, (512, 512))
transform = transforms.ToTensor()
input_tensor = transform(img_resized).unsqueeze(0).to(DEVICE)

print("currently underway...")
with torch.no_grad():
    _ = model(input_tensor)


def process_feature_map(feature_tensor, original_size):
    fmap = torch.mean(feature_tensor.squeeze(0), dim=0).numpy()

    fmap = fmap - np.min(fmap)
    fmap = fmap / (np.max(fmap) + 1e-8)
    fmap = np.uint8(255 * fmap)

    fmap_resized = cv2.resize(fmap, (original_size[1], original_size[0]))

    heatmap = cv2.applyColorMap(fmap_resized, cv2.COLORMAP_JET)
    return heatmap


print("generating...")
heatmap_aspp = process_feature_map(activation_maps['ASPP'], (h, w))
heatmap_edge = process_feature_map(activation_maps['EDGE'], (h, w))
heatmap_gam = process_feature_map(activation_maps['GAM'], (h, w))

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

axes[0].imshow(original_img_rgb)
axes[0].set_title("Original Image")
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(heatmap_aspp, cv2.COLOR_BGR2RGB))
axes[1].set_title("Feature Map: ASPP")
axes[1].axis('off')

axes[2].imshow(cv2.cvtColor(heatmap_edge, cv2.COLOR_BGR2RGB))
axes[2].set_title("Feature Map: EDGE (GCL)")
axes[2].axis('off')

axes[3].imshow(cv2.cvtColor(heatmap_gam, cv2.COLOR_BGR2RGB))
axes[3].set_title("Feature Map: GAM (Final Attention)")
axes[3].axis('off')

plt.tight_layout()
plt.savefig('feature_interaction_visualization.png', dpi=300)
print("save: feature_interaction_visualization.png")
plt.show()