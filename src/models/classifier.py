import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.core.schema import SampleRecord
from src.data.bus_bra import BUSBRAImageDataset


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.12, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


class BackboneWithEmbeddings(nn.Module):
    """Wraps ConvNeXt-Tiny or ResNet-50 so forward() can return both logits and L2-normalized embeddings."""

    def __init__(self, backbone_name: str = "convnext_tiny", num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()

        if "convnext" in self.backbone_name:
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            in_features = net.classifier[2].in_features
            net.classifier[2] = nn.Identity()
            self.encoder = net
            self.head = nn.Linear(in_features, num_classes)
        else:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
            self.head = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = False):
        feat = self.encoder(x)
        if feat.ndim > 2:
            feat = torch.flatten(feat, 1)
        logits = self.head(feat)
        if return_embedding:
            norm_feat = nn.functional.normalize(feat, p=2, dim=1)
            return logits, norm_feat
        return logits


class UltrasoundClassifier:
    """Base CV Classifier for BUS-BRA with class-balanced training, uncertainty & embedding extraction."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        pretrained: bool = True,
        image_size: int = 224,
        batch_size: int = 32,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        device: str = "auto",
    ) -> None:
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.backbone_name = backbone
        self.pretrained = pretrained
        self.image_size = image_size
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.train_tf, self.eval_tf = build_transforms(image_size)
        self.model = BackboneWithEmbeddings(backbone, num_classes=2, pretrained=pretrained).to(self.device)

    def clone_state(self) -> Dict[str, torch.Tensor]:
        return copy.deepcopy(self.model.state_dict())

    def load_state(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(copy.deepcopy(state_dict))
        self.model.to(self.device)

    def reset_fresh_pretrained(self) -> None:
        """Re-initialize from clean ImageNet weights before retraining on an expanded Active Learning set."""
        self.model = BackboneWithEmbeddings(
            self.backbone_name, num_classes=2, pretrained=self.pretrained
        ).to(self.device)

    def fit(
        self,
        train_records: List[SampleRecord],
        val_records: List[SampleRecord],
        epochs: int = 18,
    ) -> Dict[str, float]:
        train_ds = BUSBRAImageDataset(train_records, transform=self.train_tf)
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0
        )

        # Compute inverse class frequency weights to handle benign/malignant imbalance
        labels = np.array([r.label for r in train_records])
        n_pos = max(1, int((labels == 1).sum()))
        n_neg = max(1, int((labels == 0).sum()))
        total = n_pos + n_neg
        class_weights = torch.tensor(
            [total / (2.0 * n_neg), total / (2.0 * n_pos)],
            dtype=torch.float32,
            device=self.device,
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        best_auc = -1.0
        best_state = self.clone_state()
        best_val_metrics: Dict[str, float] = {}

        for _ in range(epochs):
            self.model.train()
            for imgs, targets, _ in train_loader:
                imgs = imgs.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad()
                logits = self.model(imgs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
            scheduler.step()

            val_metrics, _ = self.evaluate(val_records)
            if val_metrics["auc_roc"] >= best_auc:
                best_auc = val_metrics["auc_roc"]
                best_state = self.clone_state()
                best_val_metrics = val_metrics

        self.load_state(best_state)
        return best_val_metrics

    @torch.no_grad()
    def infer_records(self, records: List[SampleRecord]) -> np.ndarray:
        """
        Run inference on records, mutating each record's pred_prob, pred_label, cv_uncertainty, and loss_value.
        Returns L2-normalized embeddings array of shape (N, D).
        """
        self.model.eval()
        ds = BUSBRAImageDataset(records, transform=self.eval_tf)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        criterion = nn.CrossEntropyLoss(reduction="none")

        id_to_rec = {r.sample_id: r for r in records}
        all_embeddings: List[np.ndarray] = []

        for imgs, targets, sample_ids in loader:
            imgs = imgs.to(self.device)
            targets_t = targets.to(self.device)
            logits, emb = self.model(imgs, return_embedding=True)
            probs = torch.softmax(logits, dim=1)
            losses = criterion(logits, targets_t)

            # Normalized binary Shannon entropy in [0, 1]
            eps = 1e-8
            entropy = -torch.sum(probs * torch.log(probs + eps), dim=1) / np.log(2.0)

            probs_np = probs.cpu().numpy()
            ent_np = np.clip(entropy.cpu().numpy(), 0.0, 1.0)
            loss_np = losses.cpu().numpy()
            emb_np = emb.cpu().numpy()
            all_embeddings.append(emb_np)

            for i, sid in enumerate(sample_ids):
                rec = id_to_rec[sid]
                rec.pred_prob = float(probs_np[i, 1])
                rec.pred_label = int(probs_np[i, 1] >= 0.5)
                rec.cv_uncertainty = float(ent_np[i])
                rec.loss_value = float(loss_np[i])

        return np.vstack(all_embeddings) if all_embeddings else np.zeros((0, 512), dtype=np.float32)

    def evaluate(self, records: List[SampleRecord]) -> Tuple[Dict[str, float], np.ndarray]:
        embeddings = self.infer_records(records)
        y_true = np.array([r.label for r in records])
        y_prob = np.array([r.pred_prob for r in records])
        y_pred = np.array([r.pred_label for r in records])

        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_prob))
        else:
            auc = 0.5

        acc = float(accuracy_score(y_true, y_pred))
        bal_acc = float(balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / max(1, tp + fn))
        specificity = float(tn / max(1, tn + fp))

        metrics = {
            "auc_roc": round(auc, 4),
            "macro_f1": round(macro_f1, 4),
            "balanced_acc": round(bal_acc, 4),
            "accuracy": round(acc, 4),
            "sensitivity_malignant": round(sensitivity, 4),
            "specificity_benign": round(specificity, 4),
        }
        return metrics, embeddings
