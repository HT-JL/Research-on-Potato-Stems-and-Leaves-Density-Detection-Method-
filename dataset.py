import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random


def cv_imread(file_path, flags=cv2.IMREAD_COLOR):
    try:
        cv_img = cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), flags)
        return cv_img
    except Exception as e:
        print(f"false {file_path}, error: {e}")
        return None


class PotatoDataset(Dataset):
    def __init__(self, image_dir, mask_dir, file_list, patch_size=(512, 512), mode='train'):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.patch_size = patch_size
        self.mode = mode

        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
        self.samples = []

        for img_name in file_list:
            img_path = os.path.join(image_dir, img_name)
            base_name = os.path.splitext(img_name)[0]

            mask_path = None
            for ext in valid_extensions:
                potential_mask = os.path.join(mask_dir, base_name + ext)
                if os.path.exists(potential_mask):
                    mask_path = potential_mask
                    break

            if mask_path is not None:
                self.samples.append((img_path, mask_path))

        print(f"---> [{self.mode.upper()}] Loading completed： {len(self.samples)} ")
        self.to_tensor = transforms.ToTensor()

    def siox_processing(self, image_cv):
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(image_cv, markers)
        final_mask = np.zeros_like(image_cv[:, :, 0], dtype=np.float32)
        final_mask[markers == -1] = 1
        final_mask[markers > 1] = 1
        return final_mask

    def get_crop(self, image, mask):
        h, w = image.shape[:2]
        ph, pw = self.patch_size

        if h <= ph or w <= pw:
            return cv2.resize(image, self.patch_size), cv2.resize(mask, self.patch_size,
                                                                  interpolation=cv2.INTER_NEAREST)

        if self.mode == 'train':
            for _ in range(10):
                top = random.randint(0, h - ph)
                left = random.randint(0, w - pw)
                mask_patch = mask[top:top + ph, left:left + pw]
                if np.sum(mask_patch > 0) > (ph * pw * 0.02):
                    break
        else:
            top = (h - ph) // 2
            left = (w - pw) // 2
            mask_patch = mask[top:top + ph, left:left + pw]

        image_patch = image[top:top + ph, left:left + pw]
        return image_patch, mask_patch

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image_cv = cv_imread(img_path, cv2.IMREAD_COLOR)
        mask_cv = cv_imread(mask_path, cv2.IMREAD_GRAYSCALE)
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

        image_patch, mask_patch = self.get_crop(image_cv, mask_cv)

        siox_mask = self.siox_processing(image_patch)
        mask_combined = (mask_patch / 255.0) * siox_mask
        mask_combined = np.where(mask_combined > 0.5, 1.0, 0.0).astype(np.float32)

        if self.mode == 'train' and random.random() > 0.5:
            image_patch = cv2.flip(image_patch, 1)
            mask_combined = cv2.flip(mask_combined, 1)

        image_tensor = self.to_tensor(image_patch)
        mask_tensor = torch.tensor(mask_combined).unsqueeze(0)

        return image_tensor, mask_tensor