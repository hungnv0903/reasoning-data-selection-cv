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
    """Wraps DenseNet-121, ResNet-34/50, or ConvNeXt-Tiny to output logits and L2-normalized embeddings."""

    def __init__(self, backbone_name: str = "densenet121", num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()

        if "densenet" in self.backbone_name:
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            net = models.densenet121(weights=weights)
            in_features = net.classifier.in_features
            net.classifier = nn.Identity()
            self.encoder = net
            self.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))
        elif "resnet34" in self.backbone_name:
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            net = models.resnet34(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
            self.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))
        elif "convnext" in self.backbone_name:
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            in_features = net.classifier[2].in_features
            net.classifier[2] = nn.Identity()
            self.encoder = net
            self.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))
        else:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            net = models.resnet50(weights=weights)
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
            self.head = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, num_classes))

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
    """
    Base CV Classifier for BUS-BRA featuring:
      - Two-phase fine-tuning (head warmup -> differential LR full fine-tuning) to prevent small-sample collapse
      - Validation-calibrated decision threshold (maximizing Val Macro-F1 without touching Test set)
    """

    def __init__(
        self,
        backbone: str = "densenet121",
        pretrained: bool = True,
        image_size: int = 224,
        batch_size: int = 16,
        lr: float = 1e-4,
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
        self.decision_threshold: float = 0.5
        self.train_tf, self.eval_tf = build_transforms(image_size)
        self.model = BackboneWithEmbeddings(backbone, num_classes=2, pretrained=pretrained).to(self.device)

    def clone_state(self) -> Dict[str, object]:
        return {
            "weights": copy.deepcopy(self.model.state_dict()),
            "threshold": float(self.decision_threshold),
        }

    def load_state(self, state: Dict[str, object]) -> None:
        if "weights" in state:
            self.model.load_state_dict(copy.deepcopy(state["weights"]))  # type: ignore[arg-type]
            self.decision_threshold = float(state.get("threshold", 0.5))  # type: ignore[arg-type]
        else:
            self.model.load_state_dict(copy.deepcopy(state))  # type: ignore[arg-type]
        self.model.to(self.device)

    def reset_fresh_pretrained(self) -> None:
        self.model = BackboneWithEmbeddings(
            self.backbone_name, num_classes=2, pretrained=self.pretrained
        ).to(self.device)
        self.decision_threshold = 0.5

    def _calibrate_threshold_on_val(self, val_records: List[SampleRecord]) -> float:
        """Select optimal probability threshold on Validation set maximizing Macro-F1."""
        self.infer_records(val_records)
        y_true = np.array([r.label for r in val_records])
        y_prob = np.array([r.pred_prob for r in val_records])
        if len(np.unique(y_true)) < 2:
            return 0.5

        best_th = 0.5
        best_f1 = -1.0
        for th in np.linspace(0.25, 0.75, 26):
            preds = (y_prob >= th).astype(int)
            score = float(f1_score(y_true, preds, average="macro", zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        return best_th

    def fit(
        self,
        train_records: List[SampleRecord],
        val_records: List[SampleRecord],
        epochs: int = 20,
    ) -> Dict[str, float]:
        train_ds = BUSBRAImageDataset(train_records, transform=self.train_tf)
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0
        )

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

        warmup_epochs = min(3, max(1, epochs // 5)) if self.pretrained else 0

        # Phase 1: Linear head warmup (prevents random head gradients from corrupting pretrained encoder)
        if warmup_epochs > 0:
            for p in self.model.encoder.parameters():
                p.requires_grad = False
            head_opt = torch.optim.AdamW(
                self.model.head.parameters(), lr=self.lr * 5.0, weight_decay=self.weight_decay
            )
            for _ in range(warmup_epochs):
                self.model.train()
                for imgs, targets, _ in train_loader:
                    imgs, targets = imgs.to(self.device), targets.to(self.device)
                    head_opt.zero_grad()
                    loss = criterion(self.model(imgs), targets)
                    loss.backward()
                    head_opt.step()

        # Phase 2: Full fine-tuning with differential learning rates & gradient clipping
        for p in self.model.encoder.parameters():
            p.requires_grad = True

        fine_epochs = max(1, epochs - warmup_epochs)
        optimizer = torch.optim.AdamW(
            [
                {"params": self.model.encoder.parameters(), "lr": self.lr},
                {"params": self.model.head.parameters(), "lr": self.lr * 3.0},
            ],
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=fine_epochs)

        best_auc = -1.0
        best_weights = copy.deepcopy(self.model.state_dict())

        for _ in range(fine_epochs):
            self.model.train()
            for imgs, targets, _ in train_loader:
                imgs = imgs.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad()
                logits = self.model(imgs)
                loss = criterion(logits, targets)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            scheduler.step()

            val_metrics, _ = self.evaluate(val_records)
            if val_metrics["auc_roc"] >= best_auc:
                best_auc = val_metrics["auc_roc"]
                best_weights = copy.deepcopy(self.model.state_dict())

        self.model.load_state_dict(best_weights)
        self.decision_threshold = self._calibrate_threshold_on_val(val_records)
        best_val_metrics, _ = self.evaluate(val_records)
        return best_val_metrics

    @torch.no_grad()
    def infer_records(self, records: List[SampleRecord]) -> np.ndarray:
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
                rec.pred_label = int(probs_np[i, 1] >= self.decision_threshold)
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
