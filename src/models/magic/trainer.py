"""MAGIC模型训练器"""

import logging
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader

from .model import MAGIC

logger = logging.getLogger("cybershield.magic")


class MAGICTrainer:
    """MAGIC自监督预训练"""

    def __init__(self, model: MAGIC, lr: float = 0.001, device: str = "auto"):
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        self.model = model.to(self.device)
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.history = {"train_loss": [], "val_loss": [], "val_auc": []}

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0
        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            result = self.model.train_step(data)
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += result["loss"].item()
        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        self.model.eval()
        all_scores, all_labels = [], []
        total_loss = 0
        for data in loader:
            data = data.to(self.device)
            result = self.model.train_step(data)
            total_loss += result["loss"].item()
            scores = self.model.anomaly_score(data)
            all_scores.append(scores.cpu())
            all_labels.append(data.y.cpu())

        scores = torch.cat(all_scores)
        labels = torch.cat(all_labels)

        # AUC-ROC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(labels.numpy(), scores.numpy())
        except (ValueError, ImportError):
            auc = 0.0

        return {
            "loss": total_loss / max(len(loader), 1),
            "auc_roc": auc,
            "mean_normal_score": scores[labels == 0].mean().item() if (labels == 0).any() else 0,
            "mean_attack_score": scores[labels == 1].mean().item() if (labels == 1).any() else 0,
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        save_dir: str = "models/magic",
    ) -> dict:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        best_auc = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            dt = time.time() - t0

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_auc"].append(val_metrics["auc_roc"])

            if val_metrics["auc_roc"] > best_auc:
                best_auc = val_metrics["auc_roc"]
                torch.save(self.model.state_dict(), save_path / "best_model.pt")

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"AUC: {val_metrics['auc_roc']:.4f} | "
                    f"Time: {dt:.1f}s"
                )

        torch.save(self.model.state_dict(), save_path / "final_model.pt")
        logger.info(f"Training complete. Best AUC: {best_auc:.4f}")
        return self.history
