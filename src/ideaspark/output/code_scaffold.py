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
        num_classes: int = 1,
        backbone: str = "resnet50",
        pretrained: bool = True,
    ):
        """
        Initialize the model.
        
        Args:
            in_channels: Number of input channels (default: 3 for RGB)
            num_classes: Number of output classes (default: 1 for binary segmentation)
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
        # TODO: Apply transferred method here
        processed = features  # Placeholder
        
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
    Combined loss function for {title}.
    
    Combines BCE loss with Dice loss for better boundary optimization.
    """
    
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        """
        Initialize loss function.
        
        Args:
            bce_weight: Weight for BCE loss
            dice_weight: Weight for Dice loss
        """
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
    
    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
        """Calculate Dice loss."""
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        return 1 - (2.0 * intersection + smooth) / (union + smooth)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate combined loss.
        
        Args:
            pred: Predicted logits (B, 1, H, W)
            target: Ground truth mask (B, 1, H, W)
            
        Returns:
            Combined loss value
        """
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
Generated at: {timestamp}
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# TODO: Import your dataset class
# from dataset import BuildingDataset

# Import model
from model_scaffold import create_model


def get_args():
    parser = argparse.ArgumentParser(description="Train {class_name}")
    parser.add_argument("--data_root", type=str, default="./data", help="Dataset root")
    parser.add_argument("--epochs", type=int, default={epochs}, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default={batch_size}, help="Batch size")
    parser.add_argument("--lr", type=float, default={lr}, help="Learning rate")
    parser.add_argument("--backbone", type=str, default="{backbone}", help="Backbone network")
    parser.add_argument("--save_dir", type=str, default="./checkpoints", help="Save directory")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    # TODO: Implement metric computation (IoU, F1, etc.)
    total_iou = 0.0
    count = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        outputs = torch.sigmoid(model(images))
        preds = (outputs > 0.5).float()
        
        intersection = (preds * masks).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3)) - intersection
        iou = (intersection + 1e-6) / (union + 1e-6)
        total_iou += iou.mean().item()
        count += 1
    return total_iou / max(count, 1)


def main():
    args = get_args()
    device = torch.device(f"cuda:{{args.gpu}}" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = create_model(backbone=args.backbone).to(device)
    
    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Loss
    from model_scaffold import {class_name}Loss
    criterion = {class_name}Loss()
    
    # TODO: Create dataset and dataloader
    # train_dataset = BuildingDataset(args.data_root, split="train")
    # val_dataset = BuildingDataset(args.data_root, split="val")
    # train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    # val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    print(f"Training {{type(model).__name__}} on {{device}}")
    print(f"Parameters: {{sum(p.numel() for p in model.parameters()):,}}")
    
    best_iou = 0.0
    os.makedirs(args.save_dir, exist_ok=True)
    
    for epoch in range(args.epochs):
        t0 = time.time()
        # train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # val_iou = validate(model, val_loader, device)
        scheduler.step()
        
        # TODO: Uncomment after dataset is ready
        # print(f"Epoch [{{epoch+1}}/{{args.epochs}}] Loss: {{train_loss:.4f}} IoU: {{val_iou:.4f}} Time: {{time.time()-t0:.1f}}s")
        # if val_iou > best_iou:
        #     best_iou = val_iou
        #     torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pth"))
    
    print(f"Training complete. Best IoU: {{best_iou:.4f}}")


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
        
        return MODEL_TEMPLATE.format(
            title=idea.title,
            class_name=class_name,
            transferred_method=idea.transferred_method,
            source_domain=idea.source_domain,
            painpoint=idea.painpoint[:200] + "..." if len(idea.painpoint) > 200 else idea.painpoint,
            components_list=components_list,
            core_module_init=core_module_init,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
    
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
        
        return TRAIN_TEMPLATE.format(
            title=idea.title,
            class_name=class_name,
            epochs=training_config.get("epochs", 100),
            batch_size=training_config.get("batch_size", 16),
            lr=training_config.get("lr", 1e-4),
            backbone=training_config.get("backbone", "resnet50"),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
    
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
        
        if feasibility and feasibility.dependencies:
            # Merge, dedup
            all_deps = list(base_deps)
            base_names = {d.split(">=")[0].split("==")[0].lower() for d in base_deps}
            for dep in feasibility.dependencies:
                dep_name = dep.split(">=")[0].split("==")[0].lower()
                if dep_name not in base_names:
                    all_deps.append(dep)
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
        """Generate core module initialization code."""
        method = idea.transferred_method.lower()
        
        if "transformer" in method or "attention" in method:
            return """self.core_module = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=64, nhead=8),
            num_layers=6
        )"""
        
        elif "diffusion" in method:
            return """# Diffusion module - requires diffusers library
        # self.core_module = diffusers.UNet2DModel(...)
        self.core_module = nn.Identity()  # Placeholder"""
        
        elif "mamba" in method or "state space" in method:
            return """# State space model - requires mamba-ssm library
        # self.core_module = mamba_ssm.Mamba(...)
        self.core_module = nn.Identity()  # Placeholder"""
        
        elif "graph" in method or "gnn" in method:
            return """# Graph neural network - requires torch_geometric
        # self.core_module = torch_geometric.nn.GATConv(...)
        self.core_module = nn.Identity()  # Placeholder"""
        
        elif "prompt" in method:
            return """# Visual prompt tuning
        self.prompt_embeddings = nn.Parameter(torch.randn(1, 10, 64))
        self.core_module = nn.Identity()"""
        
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
