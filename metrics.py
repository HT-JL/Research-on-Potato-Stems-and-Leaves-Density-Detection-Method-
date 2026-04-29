import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DiceBCELoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBCELoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='mean')

        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice_loss = 1 - (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)

        return bce_loss + dice_loss


class Evaluator:
    def __init__(self, num_classes=2):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
        self.boundary_iou_sum = 0.0
        self.boundary_iou_count = 0

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_classes)
        label = self.num_classes * gt_image[mask].astype('int') + pre_image[mask].astype('int')
        count = np.bincount(label, minlength=self.num_classes ** 2)
        confusion_matrix = count.reshape(self.num_classes, self.num_classes)
        return confusion_matrix

    def _get_boundary(self, mask, dilation_ratio=0.02):
        b, c, h, w = mask.shape
        kernel_size = int(np.sqrt(h ** 2 + w ** 2) * dilation_ratio)
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size < 3:
            kernel_size = 3

        dilated = F.max_pool2d(mask.float(), kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        eroded = -F.max_pool2d(-mask.float(), kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

        boundary = dilated - eroded
        return boundary > 0.5

    def _calculate_boundary_iou(self, y_true, y_pred):
        gt_b = self._get_boundary(y_true)
        pred_b = self._get_boundary(y_pred)

        intersection = (gt_b & pred_b).sum(dim=(1, 2, 3)).float()
        union = (gt_b | pred_b).sum(dim=(1, 2, 3)).float()

        iou = (intersection + 1e-7) / (union + 1e-7)
        return iou.sum().item(), iou.size(0)

    def add_batch(self, gt_image, pre_image):
        if pre_image.is_floating_point():
            pre_image = (pre_image > 0.5).long()

        gt_np = gt_image.cpu().numpy().astype(np.int64)
        pre_np = pre_image.cpu().numpy().astype(np.int64)
        self.confusion_matrix += self._generate_matrix(gt_np, pre_np)

        if gt_image.dim() == 3:
            gt_image = gt_image.unsqueeze(1)
        if pre_image.dim() == 3:
            pre_image = pre_image.unsqueeze(1)

        b_iou_sum, count = self._calculate_boundary_iou(gt_image, pre_image)
        self.boundary_iou_sum += b_iou_sum
        self.boundary_iou_count += count

    def get_metrics(self):
        class_acc = np.diag(self.confusion_matrix) / (self.confusion_matrix.sum(axis=1) + 1e-7)
        mPA = np.nanmean(class_acc)

        iou = np.diag(self.confusion_matrix) / (
                self.confusion_matrix.sum(axis=1) + self.confusion_matrix.sum(axis=0) -
                np.diag(self.confusion_matrix) + 1e-7)
        mIoU = np.nanmean(iou)

        TP = self.confusion_matrix[1, 1]
        FP = self.confusion_matrix[0, 1]
        FN = self.confusion_matrix[1, 0]
        F1_score = (2 * TP) / (2 * TP + FP + FN + 1e-7)

        Boundary_IoU = self.boundary_iou_sum / (self.boundary_iou_count + 1e-7)

        return {
            "mIoU": mIoU,
            "F1_Score": F1_score,
            "mPA": mPA,
            "B-IoU": Boundary_IoU
        }

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
        self.boundary_iou_sum = 0.0
        self.boundary_iou_count = 0