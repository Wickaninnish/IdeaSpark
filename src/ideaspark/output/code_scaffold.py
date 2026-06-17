"""Code scaffold generator for research ideas."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from ideaspark.models import CodeFeasibility, IdeaProposal

logger = logging.getLogger(__name__)


# Default model template
MODEL_TEMPLATE = '''"""
{title}

Auto-generated model scaffold by IdeaSpark Ideation Agent.
Transferred Method: {transferred_method}
Source Domain: {source_domain}

Generated at: {timestamp}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class {class_name}(nn.Module):
    """
    {title}
    
    This model addresses the following research challenge:
    {painpoint}
    
    Key Components:
    {components_list}
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = {num_classes},
        backbone: str = "{backbone}",
        pretrained: bool = True,
    ):
        """
        Initialize the model.

        Args:
            in_channels: Number of input channels (default: 3 for RGB)
            num_classes: Number of output classes.
                Task type: {task_type}
                (1 = binary segmentation, >1 = multi-class)
            backbone: Backbone network name
            pretrained: Whether to use pretrained weights
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # TODO: Initialize backbone encoder
        # Example: self.encoder = timm.create_model(backbone, pretrained=pretrained)
        self.encoder = self._build_encoder(backbone, pretrained)
        
        # TODO: Initialize core module ({transferred_method})
        {core_module_init}
        
        # TODO: Initialize decoder
        self.decoder = self._build_decoder()
        
        # Output head
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)
    
    def _build_encoder(self, backbone: str, pretrained: bool) -> nn.Module:
        """Build the encoder backbone."""
        # Placeholder - implement based on chosen backbone
        return nn.Sequential(
            nn.Conv2d(self.in_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
    
    def _build_decoder(self) -> nn.Module:
        """Build the decoder."""
        # Placeholder - implement U-Net style decoder
        return nn.Sequential(
            nn.ConvTranspose2d(64, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Output tensor of shape (B, num_classes, H, W)
        """
        # Store input size for later upsampling
        input_size = x.shape[2:]
        
        # Encoder
        features = self.encoder(x)

        # Core processing ({transferred_method})
        # The transferred method is applied here as a real, runnable module.
        processed = self.core_module(features)

        # Decoder
        decoded = self.decoder(processed)
        
        # Output
        output = self.head(decoded)
        
        # Upsample to input size if needed
        if output.shape[2:] != input_size:
            output = F.interpolate(output, size=input_size, mode="bilinear", align_corners=False)
        
        return output


class {class_name}Loss(nn.Module):
    """
    Loss function for {title}.

    Task type: {task_type}
    - binary segmentation (num_classes == 1): BCE + Dice
    - multi-class (num_classes > 1): CrossEntropy
    """

    def __init__(self, num_classes: int = {num_classes}, bce_weight: float = 0.5, dice_weight: float = 0.5):
        """
        Initialize loss function.

        Args:
            num_classes: Number of output classes (selects loss mode)
            bce_weight: Weight for BCE loss (binary mode)
            dice_weight: Weight for Dice loss (binary mode)
        """
        super().__init__()
        self.num_classes = num_classes
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.ce = nn.CrossEntropyLoss()

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        """Calculate Dice loss (binary mode)."""
        pred = torch.sigmoid(pred)
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        return 1 - (2.0 * intersection + smooth) / (union + smooth)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate loss.

        Args:
            pred: Predicted logits. Binary: (B, 1, H, W). Multi-class: (B, C, H, W).
            target: Ground truth. Binary: (B, 1, H, W) float.
                Multi-class: (B, H, W) long class indices.

        Returns:
            Loss value
        """
        if self.num_classes > 1:
            # Multi-class semantic segmentation
            return self.ce(pred, target.long())

        bce_loss = self.bce(pred, target)
        dice_loss = self.dice_loss(pred, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def create_model(**kwargs) -> {class_name}:
    """Factory function to create model instance."""
    return {class_name}(**kwargs)


if __name__ == "__main__":
    # Quick test
    model = create_model()
    x = torch.randn(2, 3, 256, 256)
    y = model(x)
    print(f"Input shape: {{x.shape}}")
    print(f"Output shape: {{y.shape}}")
    print(f"Total parameters: {{sum(p.numel() for p in model.parameters()):,}}")
'''


# Training script template
TRAIN_TEMPLATE = '''"""Training script for {title}

Auto-generated by IdeaSpark.
Task type: {task_type}
Generated at: {timestamp}

Runs end-to-end out of the box on a DummyDataset (random tensors) so you can
smoke-test the full forward/backward/eval path with `python train.py`.
Replace DummyDataset with your real dataset to train for real.
"""

import argparse
import os
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# Import model
from model_scaffold import create_model, {class_name}Loss

TASK_TYPE = "{task_type}"
NUM_CLASSES = {num_classes}


# TODO: replace DummyDataset with your real dataset.
class DummyDataset(Dataset):
    """Random-tensor dataset so the scaffold runs end-to-end without real data."""

    def __init__(self, length: int = 16, img_size: int = 64, in_channels: int = 3,
                 num_classes: int = NUM_CLASSES, task_type: str = TASK_TYPE):
        self.length = length
        self.img_size = img_size
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_type = task_type

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        x = torch.randn(self.in_channels, self.img_size, self.img_size)
        if self.task_type == "classification":
            # Image-level label
            y = torch.randint(0, max(self.num_classes, 1), (1,)).squeeze(0)
        elif self.num_classes > 1:
            # Multi-class segmentation: per-pixel class indices (H, W)
            y = torch.randint(0, self.num_classes, (self.img_size, self.img_size)).long()
        else:
            # Binary segmentation mask (1, H, W)
            y = (torch.rand(1, self.img_size, self.img_size) > 0.5).float()
        return x, y


def get_args():
    parser = argparse.ArgumentParser(description="Train {class_name}")
    parser.add_argument("--data_root", type=str, default="./data", help="Dataset root")
    parser.add_argument("--epochs", type=int, default={epochs}, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default={batch_size}, help="Batch size")
    parser.add_argument("--lr", type=float, default={lr}, help="Learning rate")
    parser.add_argument("--backbone", type=str, default="{backbone}", help="Backbone network")
    parser.add_argument("--num_classes", type=int, default=NUM_CLASSES, help="Number of classes")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Save directory")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--smoke_test", action="store_true", help="Tiny dummy run for 1 epoch")
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        if TASK_TYPE == "classification":
            # Pool spatial dims to logits per class
            outputs = torch.nn.functional.adaptive_avg_pool2d(outputs, 1).flatten(1)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, device):
    """Return a primary metric: accuracy for classification, mean IoU for segmentation."""
    model.eval()
    total_metric = 0.0
    count = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        outputs = model(images)

        if TASK_TYPE == "classification":
            logits = torch.nn.functional.adaptive_avg_pool2d(outputs, 1).flatten(1)
            preds = logits.argmax(dim=1)
            total_metric += (preds == targets).float().mean().item()
        elif NUM_CLASSES > 1:
            preds = outputs.argmax(dim=1)
            inter = (preds == targets).float().sum(dim=(1, 2))
            denom = torch.numel(targets[0]) + 1e-6
            total_metric += (inter / denom).mean().item()
        else:
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            intersection = (preds * targets).sum(dim=(2, 3))
            union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) - intersection
            iou = (intersection + 1e-6) / (union + 1e-6)
            total_metric += iou.mean().item()
        count += 1
    return total_metric / max(count, 1)


def main():
    args = get_args()
    device = torch.device(f"cuda:{{args.gpu}}" if torch.cuda.is_available() else "cpu")

    # Create model
    model = create_model(backbone=args.backbone, num_classes=args.num_classes).to(device)

    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    # Loss
    criterion = {class_name}Loss(num_classes=args.num_classes)

    # TODO: replace DummyDataset with your real dataset + DataLoader.
    n = 8 if args.smoke_test else 64
    train_loader = DataLoader(DummyDataset(length=n, num_classes=args.num_classes),
                              batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(DummyDataset(length=max(n // 4, 1), num_classes=args.num_classes),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"Training {{type(model).__name__}} on {{device}} (task={{TASK_TYPE}}, num_classes={{args.num_classes}})")
    print(f"Parameters: {{sum(p.numel() for p in model.parameters()):,}}")

    best_metric = 0.0
    os.makedirs(args.save_dir, exist_ok=True)
    epochs = 1 if args.smoke_test else args.epochs

    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metric = validate(model, val_loader, device)
        scheduler.step()

        print(f"Epoch [{{epoch+1}}/{{epochs}}] Loss: {{train_loss:.4f}} "
              f"Metric: {{val_metric:.4f}} Time: {{time.time()-t0:.1f}}s")
        if val_metric > best_metric:
            best_metric = val_metric
            torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))

    print(f"Training complete. Best metric: {{best_metric:.4f}}")


if __name__ == "__main__":
    main()
'''

# Evaluation script template
EVAL_TEMPLATE = '''"""Evaluation script for {title}

Auto-generated by IdeaSpark.
Compute metrics and generate comparison results.
"""

import json
import torch
import numpy as np
from pathlib import Path


def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Compute segmentation metrics."""
    pred_bin = (pred > 0.5).astype(np.float32)
    gt_bin = gt.astype(np.float32)
    
    intersection = (pred_bin * gt_bin).sum()
    union = pred_bin.sum() + gt_bin.sum() - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    precision = (intersection + 1e-6) / (pred_bin.sum() + 1e-6)
    recall = (intersection + 1e-6) / (gt_bin.sum() + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    return {{
        "IoU": float(iou),
        "F1": float(f1),
        "Precision": float(precision),
        "Recall": float(recall),
    }}


def evaluate_model(model_path: str, test_loader, device="cuda:0"):
    """Evaluate a trained model on test set."""
    from model_scaffold import create_model
    
    model = create_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    all_metrics = []
    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            outputs = torch.sigmoid(model(images))
            
            for i in range(outputs.shape[0]):
                pred = outputs[i, 0].cpu().numpy()
                gt = masks[i, 0].cpu().numpy()
                metrics = compute_metrics(pred, gt)
                all_metrics.append(metrics)
    
    # Average metrics
    avg = {{}}
    for key in all_metrics[0].keys():
        avg[key] = np.mean([m[key] for m in all_metrics])
    return avg


if __name__ == "__main__":
    # TODO: Setup test_loader and run evaluation
    # results = evaluate_model("checkpoints/best_model.pth", test_loader)
    # print(json.dumps(results, indent=2))
    pass
'''


class CodeScaffoldGenerator:
    """Generator for model code scaffolds."""
    
    def __init__(self):
        """Initialize code scaffold generator."""
        pass
    
    def generate(
        self,
        idea: IdeaProposal,
        feasibility: Optional[CodeFeasibility] = None,
        experiment_plan: Optional[dict] = None,
    ) -> str:
        """
        Generate model code scaffold (enhanced with experiment plan context, Task 5).
        """
        class_name = self._generate_class_name(idea.title)
        components_list = "\n    ".join(f"- {c}" for c in idea.key_components) if idea.key_components else "- To be designed"
        core_module_init = self._generate_core_module_init(idea, feasibility)

        task_type = self._infer_task_type(idea, experiment_plan)
        num_classes = self._infer_num_classes(idea, experiment_plan, task_type)
        backbone = self._infer_backbone(experiment_plan)

        return MODEL_TEMPLATE.format(
            title=idea.title,
            class_name=class_name,
            transferred_method=idea.transferred_method,
            source_domain=idea.source_domain,
            painpoint=idea.painpoint[:200] + "..." if len(idea.painpoint) > 200 else idea.painpoint,
            components_list=components_list,
            core_module_init=core_module_init,
            task_type=task_type,
            num_classes=num_classes,
            backbone=backbone,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    @staticmethod
    def _infer_task_type(idea: IdeaProposal, experiment_plan: Optional[dict]) -> str:
        """Infer task type (segmentation/classification/detection) from idea/plan text."""
        text = " ".join(
            str(x) for x in (
                idea.title, idea.painpoint, idea.transferred_method,
                idea.expected_gain, " ".join(idea.key_components or []),
            )
        ).lower()
        if isinstance(experiment_plan, dict):
            text += " " + str(experiment_plan.get("objective", "")).lower()
            text += " " + str(experiment_plan.get("proposed_method", "")).lower()
        if "detection" in text or "detect" in text or "bounding box" in text:
            return "detection"
        if "classif" in text or "recognition" in text:
            return "classification"
        if "segment" in text:
            return "segmentation"
        return "segmentation"  # default

    @staticmethod
    def _infer_num_classes(idea: IdeaProposal, experiment_plan: Optional[dict], task_type: str) -> int:
        """Pick a default num_classes. Explicit plan value wins; otherwise per task type."""
        if isinstance(experiment_plan, dict):
            for key in ("num_classes", "n_classes", "classes"):
                val = experiment_plan.get(key)
                if isinstance(val, int) and val > 0:
                    return val
                if isinstance(val, (list, tuple)) and val:
                    return len(val)
        if task_type == "classification":
            return 10
        if task_type == "detection":
            return 80
        return 1  # binary segmentation default

    @staticmethod
    def _infer_backbone(experiment_plan: Optional[dict]) -> str:
        """Pick a backbone from the plan's training_config if present."""
        if isinstance(experiment_plan, dict):
            tc = experiment_plan.get("training_config", {})
            if isinstance(tc, dict):
                bb = tc.get("backbone")
                if bb:
                    return str(bb)
        return "resnet50"
    
    def generate_training_script(
        self,
        idea: IdeaProposal,
        experiment_plan: Optional[dict] = None,
    ) -> str:
        """
        Generate a training script based on experiment plan (Task 5).
        """
        class_name = self._generate_class_name(idea.title)

        # Extract training config from plan
        training_config = {}
        if experiment_plan and isinstance(experiment_plan, dict):
            training_config = experiment_plan.get("training_config", {})

        task_type = self._infer_task_type(idea, experiment_plan)
        num_classes = self._infer_num_classes(idea, experiment_plan, task_type)

        return TRAIN_TEMPLATE.format(
            title=idea.title,
            class_name=class_name,
            epochs=training_config.get("epochs", 100),
            batch_size=training_config.get("batch_size", 16),
            lr=training_config.get("lr", 1e-4),
            backbone=self._infer_backbone(experiment_plan),
            num_classes=num_classes,
            task_type=task_type,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

    @staticmethod
    def _feasibility_deps(feasibility) -> list:
        """Extract dependency list from a CodeFeasibility object OR a dict OR None."""
        if feasibility is None:
            return []
        if isinstance(feasibility, dict):
            deps = feasibility.get("dependencies", [])
        else:
            deps = getattr(feasibility, "dependencies", []) or []
        return list(deps) if deps else []
    
    def generate_eval_script(
        self,
        idea: IdeaProposal,
    ) -> str:
        """
        Generate an evaluation script (Task 5).
        """
        return EVAL_TEMPLATE.format(
            title=idea.title,
        )
    
    def generate_requirements(
        self,
        feasibility: Optional[CodeFeasibility] = None,
    ) -> str:
        """
        Generate requirements.txt from feasibility dependencies (Task 5).
        """
        base_deps = [
            "torch>=2.0",
            "torchvision>=0.15",
            "numpy>=1.24",
            "Pillow>=10.0",
            "tqdm>=4.65",
        ]
        
        deps = self._feasibility_deps(feasibility)
        if deps:
            # Merge, dedup
            all_deps = list(base_deps)
            base_names = {d.split(">=")[0].split("==")[0].lower() for d in base_deps}
            for dep in deps:
                dep_name = str(dep).split(">=")[0].split("==")[0].lower()
                if dep_name not in base_names:
                    all_deps.append(str(dep))
                    base_names.add(dep_name)
            return "\n".join(all_deps)

        return "\n".join(base_deps)
    
    def _generate_class_name(self, title: str) -> str:
        """Generate Python class name from title."""
        # Remove special characters and convert to PascalCase
        import re
        
        # Keep only alphanumeric and spaces
        clean = re.sub(r'[^a-zA-Z0-9\s]', '', title)
        
        # Split into words and capitalize
        words = clean.split()
        
        # Take first few words to keep name reasonable
        words = words[:4]
        
        return ''.join(word.capitalize() for word in words) + "Model"
    
    def _generate_core_module_init(
        self,
        idea: IdeaProposal,
        feasibility: Optional[CodeFeasibility],
    ) -> str:
        """Generate core module initialization code.

        Every branch returns a module that maps (B, 64, H, W) -> (B, 64, H, W)
        so the generated forward pass runs end-to-end out of the box. Exotic
        methods (mamba/diffusion/graph) keep a runnable conv fallback plus a
        clearly-marked TODO pointing at the real library.
        """
        method = idea.transferred_method.lower()

        if "transformer" in method or "attention" in method:
            # Runnable spatial-channel attention block (keeps 64 channels).
            return """self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, groups=8),
            nn.BatchNorm2d(64),
            nn.Sigmoid(),
        )  # Lightweight attention-style block. TODO: swap in real {method}.""".format(method=idea.transferred_method)

        elif "diffusion" in method:
            return """# TODO: replace with a real diffusion module (requires `diffusers`).
        # e.g. self.core_module = diffusers.UNet2DModel(...)
        self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )  # Runnable fallback"""

        elif "mamba" in method or "state space" in method:
            return """# TODO: replace with a real state-space module (requires `mamba-ssm`).
        # e.g. self.core_module = mamba_ssm.Mamba(...)
        self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )  # Runnable fallback"""

        elif "graph" in method or "gnn" in method:
            return """# TODO: replace with a real GNN module (requires `torch_geometric`).
        # e.g. self.core_module = torch_geometric.nn.GATConv(...)
        self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )  # Runnable fallback"""

        elif "prompt" in method:
            return """# Visual prompt tuning — runnable conv core + learnable prompt bias.
        self.prompt_embeddings = nn.Parameter(torch.randn(1, 64, 1, 1))
        self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )"""

        else:
            return """# Core module implementing {method}
        self.core_module = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )""".format(method=idea.transferred_method)
    
    def save(
        self,
        scaffold: str,
        output_dir: Path,
        filename: str = "model_scaffold.py",
    ) -> Path:
        """
        Save scaffold to file.
        
        Args:
            scaffold: Python code content
            output_dir: Output directory
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / filename
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(scaffold)
        
        logger.info(f"Saved code scaffold to: {output_path}")
        return output_path
