import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
from model import Ours_ResUNetPlusPlus
from dataset import PotatoDataset
from metrics import DiceBCELoss, Evaluator


def train_model():
    IMAGE_DIR = r'images'
    MASK_DIR = r'masks'
    PATCH_SIZE = (512, 512)
    BATCH_SIZE = 2
    EPOCHS = 100
    LR = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f" {DEVICE}")

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
    all_image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(valid_extensions)]

    train_files, val_files = train_test_split(all_image_files, test_size=0.2, random_state=42)

    train_dataset = PotatoDataset(IMAGE_DIR, MASK_DIR, file_list=train_files, patch_size=PATCH_SIZE, mode='train')
    val_dataset = PotatoDataset(IMAGE_DIR, MASK_DIR, file_list=val_files, patch_size=PATCH_SIZE, mode='val')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = Ours_ResUNetPlusPlus(num_classes=1).to(DEVICE)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    evaluator = Evaluator(num_classes=2)

    history = {'train_loss': [], 'val_loss': [], 'val_mIoU': [], 'val_F1': [], 'val_mPA': [], 'val_BIoU': []}
    best_iou = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        evaluator.reset()

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()

                evaluator.add_batch(masks, outputs)

        avg_val_loss = val_loss / len(val_loader)

        metrics_results = evaluator.get_metrics()
        val_mIoU = metrics_results['mIoU']
        val_F1 = metrics_results['F1_Score']
        val_mPA = metrics_results['mPA']
        val_BIoU = metrics_results['B-IoU']

        scheduler.step()

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_mIoU'].append(val_mIoU)
        history['val_F1'].append(val_F1)
        history['val_mPA'].append(val_mPA)
        history['val_BIoU'].append(val_BIoU)

        print(f"Epoch [{epoch + 1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        print(
            f"             | Val mIoU: {val_mIoU:.4f} | Val F1: {val_F1:.4f} | Val mPA: {val_mPA:.4f} | Val B-IoU: {val_BIoU:.4f}")

        if val_mIoU > best_iou:
            best_iou = val_mIoU
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"--> (Best mIoU: {best_iou:.4f})")

    pd.DataFrame(history).to_excel('training_history.xlsx', index=False)

    plt.figure(figsize=(18, 5))
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss Convergence')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(history['val_mIoU'], label='Val mIoU')
    plt.plot(history['val_F1'], label='Val F1-Score')
    plt.title('Main Metrics (mIoU & F1)')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(history['val_BIoU'], label='Val Boundary-IoU', color='red')
    plt.plot(history['val_mPA'], label='Val mPA', color='green')
    plt.title('Edge & Pixel Metrics')
    plt.legend()

    plt.savefig('training.png')
    plt.show()


if __name__ == '__main__':
    train_model()