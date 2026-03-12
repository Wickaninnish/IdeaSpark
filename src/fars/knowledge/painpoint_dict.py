"""Pain point dictionary for research challenges."""

import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from fars.config.settings import get_settings
from fars.llm.base import Message
from fars.llm.deepseek import DeepSeekClient
from fars.models import PainPoint, PainPointCategory

logger = logging.getLogger(__name__)


# Pre-defined pain points for building extraction
DEFAULT_PAIN_POINTS = [
    # Data Issues
    PainPoint(
        id="pp_001",
        category=PainPointCategory.DATA,
        description="标注成本高昂，高质量的建筑物标注需要专业知识和大量人工",
        severity=5,
        frequency=45,
        keywords=["annotation", "labeling", "cost", "manual"],
    ),
    PainPoint(
        id="pp_002",
        category=PainPointCategory.DATA,
        description="跨城�?跨区域泛化能力弱，模型在新城市场景下性能大幅下降",
        severity=5,
        frequency=42,
        keywords=["generalization", "cross-domain", "transfer", "domain shift"],
    ),
    PainPoint(
        id="pp_003",
        category=PainPointCategory.DATA,
        description="小样本学习困难，新场景下仅有少量标注样本时模型难以收�?,
        severity=4,
        frequency=35,
        keywords=["few-shot", "low-shot", "limited data", "small sample"],
    ),
    PainPoint(
        id="pp_004",
        category=PainPointCategory.DATA,
        description="类别不平衡严重，建筑物像素占比通常远小于背�?,
        severity=3,
        frequency=28,
        keywords=["class imbalance", "background", "foreground", "ratio"],
    ),
    
    # Model Issues
    PainPoint(
        id="pp_005",
        category=PainPointCategory.MODEL,
        description="建筑物边界模糊、锯齿化严重，细节难以精确分�?,
        severity=5,
        frequency=48,
        keywords=["boundary", "edge", "jagged", "blurry", "detail"],
    ),
    PainPoint(
        id="pp_006",
        category=PainPointCategory.MODEL,
        description="小型建筑物容易漏检，远距离或低分辨率图像中的小目标识别困难",
        severity=4,
        frequency=38,
        keywords=["small object", "miss detection", "tiny building", "resolution"],
    ),
    PainPoint(
        id="pp_007",
        category=PainPointCategory.MODEL,
        description="密集建筑物粘连，相邻建筑物边界难以区�?,
        severity=4,
        frequency=36,
        keywords=["dense", "crowded", "adhesion", "separation", "instance"],
    ),
    PainPoint(
        id="pp_008",
        category=PainPointCategory.MODEL,
        description="模型计算效率低，难以在边缘设备或大规模场景下实时应用",
        severity=3,
        frequency=25,
        keywords=["efficiency", "speed", "real-time", "computation", "edge device"],
    ),
    
    # Task Issues
    PainPoint(
        id="pp_009",
        category=PainPointCategory.TASK,
        description="高层建筑阴影遮挡，阴影导致建筑物边界误判",
        severity=4,
        frequency=32,
        keywords=["shadow", "occlusion", "tall building", "high-rise"],
    ),
    PainPoint(
        id="pp_010",
        category=PainPointCategory.TASK,
        description="不规则形状建筑物识别困难，非矩形建筑的轮廓提取不准确",
        severity=4,
        frequency=30,
        keywords=["irregular shape", "non-rectangular", "complex geometry"],
    ),
    PainPoint(
        id="pp_011",
        category=PainPointCategory.TASK,
        description="屋顶材质多样性导致纹理特征不一致，影响识别准确�?,
        severity=3,
        frequency=24,
        keywords=["roof material", "texture", "diversity", "appearance"],
    ),
    PainPoint(
        id="pp_012",
        category=PainPointCategory.TASK,
        description="非正射影像中的几何畸变，重投影导致建筑物形变",
        severity=3,
        frequency=20,
        keywords=["orthorectification", "geometric distortion", "projection"],
    ),
]


class PainPointDict:
    """Manager for research pain points dictionary."""
    
    def __init__(
        self,
        dict_path: Optional[Path] = None,
        llm: Optional[DeepSeekClient] = None,
    ):
        """
        Initialize pain point dictionary.
        
        Args:
            dict_path: Path to pain point dictionary JSON
            llm: LLM client for extracting new pain points
        """
        settings = get_settings()
        self.dict_path = dict_path or settings.painpoint_dict_path
        self.llm = llm
        self.pain_points: dict[str, PainPoint] = {}
        
        # Load or initialize
        self._load_or_initialize()
    
    def _load_or_initialize(self) -> None:
        """Load existing dictionary or initialize with defaults."""
        if self.dict_path.exists():
            self._load()
        else:
            # Initialize with default pain points
            for pp in DEFAULT_PAIN_POINTS:
                self.pain_points[pp.id] = pp
            self._save()
            logger.info(f"Initialized pain point dictionary with {len(self.pain_points)} entries")
    
    def _load(self) -> None:
        """Load pain points from JSON file."""
        try:
            with open(self.dict_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            for item in data.get("pain_points", []):
                pp = PainPoint(
                    id=item["id"],
                    category=PainPointCategory(item["category"]),
                    description=item["description"],
                    severity=item["severity"],
                    frequency=item["frequency"],
                    keywords=item.get("keywords", []),
                    source_papers=item.get("source_papers", []),
                )
                self.pain_points[pp.id] = pp
            
            logger.info(f"Loaded {len(self.pain_points)} pain points")
            
        except Exception as e:
            logger.error(f"Error loading pain point dictionary: {e}")
            # Fallback to defaults
            for pp in DEFAULT_PAIN_POINTS:
                self.pain_points[pp.id] = pp
    
    def _save(self) -> None:
        """Save pain points to JSON file."""
        self.dict_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "pain_points": [
                {
                    "id": pp.id,
                    "category": pp.category.value,
                    "description": pp.description,
                    "severity": pp.severity,
                    "frequency": pp.frequency,
                    "keywords": pp.keywords,
                    "source_papers": pp.source_papers,
                }
                for pp in self.pain_points.values()
            ]
        }
        
        with open(self.dict_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def get_all(self) -> list[PainPoint]:
        """Get all pain points."""
        return list(self.pain_points.values())
    
    def get_by_category(self, category: PainPointCategory) -> list[PainPoint]:
        """Get pain points by category."""
        return [pp for pp in self.pain_points.values() if pp.category == category]
    
    def get_by_severity(self, min_severity: int = 4) -> list[PainPoint]:
        """Get pain points with minimum severity."""
        return [pp for pp in self.pain_points.values() if pp.severity >= min_severity]
    
    def get_random(self, category: Optional[PainPointCategory] = None) -> PainPoint:
        """Get a random pain point, optionally filtered by category."""
        import random
        
        candidates = self.get_by_category(category) if category else self.get_all()
        
        # Weight by severity and frequency
        weights = [pp.severity * pp.frequency for pp in candidates]
        total = sum(weights)
        weights = [w / total for w in weights]
        
        return random.choices(candidates, weights=weights, k=1)[0]
    
    def add_pain_point(
        self,
        description: str,
        category: PainPointCategory,
        severity: int = 3,
        keywords: Optional[list[str]] = None,
    ) -> PainPoint:
        """Add a new pain point."""
        pp = PainPoint(
            id=f"pp_{uuid.uuid4().hex[:8]}",
            category=category,
            description=description,
            severity=severity,
            frequency=1,
            keywords=keywords or [],
        )
        self.pain_points[pp.id] = pp
        self._save()
        return pp
    
    def extract_from_papers(self, abstracts: list[str]) -> list[PainPoint]:
        """
        Extract pain points from paper abstracts using LLM.
        
        Args:
            abstracts: List of paper abstracts
            
        Returns:
            List of extracted PainPoint objects
        """
        if not self.llm:
            logger.warning("No LLM configured for pain point extraction")
            return []
        
        # Combine abstracts
        combined = "\n\n".join(f"Paper {i+1}:\n{abs}" for i, abs in enumerate(abstracts[:10]))
        
        prompt = f"""分析以下遥感建筑物提取领域的论文摘要，提取其中提到的研究挑战和未解决问题�?

{combined}

请以JSON格式输出提取的痛点列表：
{{
  "pain_points": [
    {{
      "description": "痛点描述（中文，50-100字）",
      "category": "data/model/task",
      "severity": 1-5,
      "keywords": ["关键�?", "关键�?"]
    }}
  ]
}}"""
        
        messages = [
            Message(role="system", content="你是遥感图像分析领域的专家，擅长识别研究挑战�?),
            Message(role="user", content=prompt),
        ]
        
        try:
            response = self.llm.chat(messages, temperature=0.3)
            
            # Parse response
            import re
            json_match = re.search(r'\{[\s\S]*\}', response.content)
            if json_match:
                data = json.loads(json_match.group())
                
                extracted = []
                for item in data.get("pain_points", []):
                    pp = self.add_pain_point(
                        description=item["description"],
                        category=PainPointCategory(item["category"]),
                        severity=item.get("severity", 3),
                        keywords=item.get("keywords", []),
                    )
                    extracted.append(pp)
                
                logger.info(f"Extracted {len(extracted)} pain points from papers")
                return extracted
                
        except Exception as e:
            logger.error(f"Error extracting pain points: {e}")
        
        return []
    
    def get_stats(self) -> dict:
        """Get statistics about the pain point dictionary."""
        by_category = {}
        for cat in PainPointCategory:
            by_category[cat.value] = len(self.get_by_category(cat))
        
        return {
            "total": len(self.pain_points),
            "by_category": by_category,
            "avg_severity": sum(pp.severity for pp in self.pain_points.values()) / len(self.pain_points),
        }
