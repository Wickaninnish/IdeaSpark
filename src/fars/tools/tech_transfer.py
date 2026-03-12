"""Technology transfer patterns library."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class TransferPattern:
    """A technology transfer pattern."""
    source_domain: str
    method_name: str
    description: str
    applicable_painpoints: list[str]  # Keywords
    example_application: str
    key_insight: str


# Pre-defined transfer patterns
TRANSFER_PATTERNS = [
    # NLP �?CV
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Transformer / Self-Attention",
        description="Transformer架构通过自注意力机制捕获序列中的长距离依赖关�?,
        applicable_painpoints=["多尺�?, "全局上下�?, "特征融合"],
        example_application="将图像patch序列类比为token序列，使用ViT进行建筑物分�?,
        key_insight="图像中的建筑物分布可以视为二维序列，全局注意力有助于理解建筑物间的空间关�?,
    ),
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Prompt Learning / Prefix Tuning",
        description="通过学习可调提示向量来适配预训练模型到下游任务",
        applicable_painpoints=["小样�?, "跨域泛化", "参数效率"],
        example_application="为每个城市学习特定的视觉提示，实现少样本跨城市建筑物提取",
        key_insight="城市风格差异可以通过轻量级提示来适配，无需重新训练整个模型",
    ),
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Masked Language Modeling",
        description="通过预测被遮蔽token来进行自监督预训�?,
        applicable_painpoints=["自监�?, "预训�?, "标注成本"],
        example_application="遮蔽图像patch进行重建，学习建筑物的结构先�?,
        key_insight="建筑物的规则几何结构使得遮蔽预测任务特别有效",
    ),
    
    # Medical Imaging �?Remote Sensing
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="U-Net / Encoder-Decoder",
        description="编码�?解码器结构，通过跳跃连接保留多尺度细�?,
        applicable_painpoints=["边界", "细节", "多尺�?],
        example_application="改进的U-Net用于高分辨率建筑物边界精细分�?,
        key_insight="医学影像中的器官边界分割与建筑物边界提取有相似的精度要求",
    ),
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="Attention U-Net",
        description="在跳跃连接中加入注意力门控，聚焦于相关区�?,
        applicable_painpoints=["小目�?, "漏检", "注意�?],
        example_application="注意力门控帮助模型聚焦于小型建筑物区�?,
        key_insight="注意力机制可以抑制背景干扰，提高小目标检测率",
    ),
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="Boundary-aware Loss",
        description="结合区域损失和边界损失的混合目标函数",
        applicable_painpoints=["边界", "锯齿", "精度"],
        example_application="将医学影像中的边界距离损失应用于建筑物边缘优�?,
        key_insight="边界损失可以直接优化建筑物轮廓的几何精度",
    ),
    
    # Generative Models �?Segmentation
    TransferPattern(
        source_domain="Image Generation",
        method_name="Diffusion Models",
        description="通过迭代去噪过程从噪声生成高质量图像",
        applicable_painpoints=["边界", "细节", "优化", "锯齿"],
        example_application="将边界优化建模为条件扩散过程，逐步精细化建筑物边缘",
        key_insight="扩散过程的迭代细化特性与边界优化的渐进式改进需求天然契�?,
    ),
    TransferPattern(
        source_domain="Image Generation",
        method_name="GAN-based Refinement",
        description="使用生成对抗网络进行图像细化和超分辨�?,
        applicable_painpoints=["分辨�?, "细节", "边界"],
        example_application="使用GAN对粗略分割结果进行边界精细化",
        key_insight="判别器可以学习真实建筑物边界的分布特�?,
    ),
    TransferPattern(
        source_domain="Image Generation",
        method_name="VAE Latent Space",
        description="变分自编码器学习数据的低维潜在表�?,
        applicable_painpoints=["泛化", "表征学习", "不确定�?],
        example_application="在潜在空间进行建筑物形状的插值和生成",
        key_insight="建筑物的规则几何特性使其在潜在空间更容易建�?,
    ),
    
    # Video Understanding �?Multi-temporal
    TransferPattern(
        source_domain="Video Understanding",
        method_name="Temporal Attention",
        description="跨帧注意力机制捕获时序动态变�?,
        applicable_painpoints=["多时�?, "变化检�?, "时序"],
        example_application="用于多时相遥感影像的建筑物变化检�?,
        key_insight="时间维度的注意力可以有效捕获建筑物的新建、拆除等变化",
    ),
    TransferPattern(
        source_domain="Video Understanding",
        method_name="Optical Flow / Motion",
        description="估计帧间像素级运动以理解场景变化",
        applicable_painpoints=["变化检�?, "对齐", "配准"],
        example_application="用于多时相影像的几何配准和变化区域定�?,
        key_insight="光流思想可以帮助处理多时相影像的配准误差",
    ),
    
    # Graph Neural Networks
    TransferPattern(
        source_domain="Graph Learning",
        method_name="Graph Neural Networks",
        description="在图结构数据上进行消息传递和特征聚合",
        applicable_painpoints=["空间关系", "拓扑", "实例分割"],
        example_application="将建筑物建模为图节点，学习建筑物间的空间关系",
        key_insight="城市中建筑物的空间分布具有明显的拓扑结构特征",
    ),
    TransferPattern(
        source_domain="Graph Learning",
        method_name="Graph Attention Networks",
        description="在图上应用注意力机制进行自适应邻域聚合",
        applicable_painpoints=["上下�?, "邻域", "关系建模"],
        example_application="对相邻建筑物应用注意力，处理密集建筑物粘连问�?,
        key_insight="注意力可以学习哪些邻近建筑物的特征对当前建筑物分割最有帮�?,
    ),
    
    # Foundation Models
    TransferPattern(
        source_domain="Foundation Models",
        method_name="SAM (Segment Anything Model)",
        description="通用分割基础模型，支持点、框等多种提示方�?,
        applicable_painpoints=["泛化", "交互�?, "零样�?],
        example_application="将SAM适配到遥感建筑物提取，实现零样本或少样本分割",
        key_insight="SAM的通用分割能力可以通过领域适配迁移到遥感场�?,
    ),
    TransferPattern(
        source_domain="Foundation Models",
        method_name="CLIP Vision-Language",
        description="视觉-语言对齐模型，学习跨模态表�?,
        applicable_painpoints=["语义理解", "跨模�?, "零样�?],
        example_application="使用文本描述引导建筑物分割，�?红色屋顶建筑'",
        key_insight="语言描述可以提供额外的语义信息帮助区分不同类型的建筑�?,
    ),
    
    # State Space Models
    TransferPattern(
        source_domain="Sequence Modeling",
        method_name="Mamba / State Space Models",
        description="高效的序列建模方法，线性复杂度处理长序�?,
        applicable_painpoints=["效率", "长距离依�?, "计算成本"],
        example_application="用Mamba替代Transformer进行高分辨率遥感图像的高效分�?,
        key_insight="状态空间模型的线性复杂度使其适合处理大幅面遥感影�?,
    ),
]


class TechTransferLibrary:
    """Library of technology transfer patterns."""
    
    def __init__(self):
        """Initialize the library."""
        self.patterns = {p.method_name: p for p in TRANSFER_PATTERNS}
    
    def get_all_patterns(self) -> list[TransferPattern]:
        """Get all transfer patterns."""
        return list(self.patterns.values())
    
    def get_by_domain(self, domain: str) -> list[TransferPattern]:
        """Get patterns from a specific source domain."""
        return [p for p in self.patterns.values() if domain.lower() in p.source_domain.lower()]
    
    def get_for_painpoint(self, keywords: list[str]) -> list[TransferPattern]:
        """Get patterns applicable to given pain point keywords."""
        results = []
        keywords_lower = [k.lower() for k in keywords]
        
        for pattern in self.patterns.values():
            for applicable in pattern.applicable_painpoints:
                if any(kw in applicable.lower() for kw in keywords_lower):
                    results.append(pattern)
                    break
        
        return results
    
    def get_random_pattern(self, exclude: Optional[list[str]] = None) -> TransferPattern:
        """Get a random pattern, optionally excluding some."""
        import random
        
        exclude = exclude or []
        candidates = [p for p in self.patterns.values() if p.method_name not in exclude]
        
        return random.choice(candidates) if candidates else random.choice(list(self.patterns.values()))
    
    def get_pattern(self, method_name: str) -> Optional[TransferPattern]:
        """Get a specific pattern by method name."""
        return self.patterns.get(method_name)
    
    def get_domains(self) -> list[str]:
        """Get list of all source domains."""
        return list(set(p.source_domain for p in self.patterns.values()))
    
    def format_for_prompt(self, patterns: list[TransferPattern]) -> str:
        """Format patterns for inclusion in LLM prompt."""
        lines = []
        for p in patterns:
            lines.append(f"### {p.method_name}")
            lines.append(f"**来源领域**: {p.source_domain}")
            lines.append(f"**方法描述**: {p.description}")
            lines.append(f"**适用场景**: {', '.join(p.applicable_painpoints)}")
            lines.append(f"**应用示例**: {p.example_application}")
            lines.append(f"**核心洞察**: {p.key_insight}")
            lines.append("")
        
        return "\n".join(lines)
