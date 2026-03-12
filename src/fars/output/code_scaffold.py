"""Code scaffold generator for research ideas."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from fars.models import CodeFeasibility, IdeaProposal

logger = logging.getLogger(__name__)


# Default model template
MODEL_TEMPLATE = '''"""
{title}

Auto-generated model scaffold by FARS Ideation Agent.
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


class CodeScaffoldGenerator:
    """Generator for model code scaffolds."""
    
    def __init__(self):
        """Initialize code scaffold generator."""
        pass
    
    def generate(
        self,
        idea: IdeaProposal,
        feasibility: Optional[CodeFeasibility] = None,
    ) -> str:
        """
        Generate model code scaffold.
        
        Args:
            idea: The research idea
            feasibility: Optional feasibility assessment
            
        Returns:
            Python code string
        """
        # Generate class name from title
        class_name = self._generate_class_name(idea.title)
        
        # Generate components list
        components_list = "\n    ".join(f"- {c}" for c in idea.key_components) if idea.key_components else "- To be designed"
        
        # Generate core module initialization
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
