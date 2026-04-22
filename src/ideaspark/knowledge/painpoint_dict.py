"""Pain point dictionary for research challenges."""

import json
import logging
import uuid
from pathlib import Path
from typing import Optional

from ideaspark.config.settings import get_settings
from ideaspark.llm.base import Message
from ideaspark.llm.deepseek import DeepSeekClient
from ideaspark.models import PainPoint, PainPointCategory

logger = logging.getLogger(__name__)


# Pre-defined pain points by discipline
DEFAULT_PAIN_POINTS_BY_DISCIPLINE = {
    "remote_sensing": [
        # Data Issues
        PainPoint(
            id="pp_001",
            category=PainPointCategory.DATA,
            description="标注成本高昂，高质量的像素级标注需要专业知识和大量人工",
            severity=5,
            frequency=45,
            keywords=["annotation", "labeling", "cost", "manual", "pixel-level"],
        ),
        PainPoint(
            id="pp_002",
            category=PainPointCategory.DATA,
            description="跨城市/跨区域泛化能力弱，模型在新城市场景下性能大幅下降",
            severity=5,
            frequency=42,
            keywords=["generalization", "cross-domain", "transfer", "domain shift"],
        ),
        PainPoint(
            id="pp_003",
            category=PainPointCategory.DATA,
            description="小样本学习困难，新场景下仅有少量标注样本时模型难以收敛",
            severity=4,
            frequency=35,
            keywords=["few-shot", "low-shot", "limited data", "small sample"],
        ),
        PainPoint(
            id="pp_004",
            category=PainPointCategory.DATA,
            description="类别不平衡严重，前景目标像素占比通常远小于背景",
            severity=3,
            frequency=28,
            keywords=["class imbalance", "background", "foreground", "ratio"],
        ),
        # Model Issues
        PainPoint(
            id="pp_005",
            category=PainPointCategory.MODEL,
            description="目标边界模糊、锯齿化严重，细节难以精确分割",
            severity=5,
            frequency=48,
            keywords=["boundary", "edge", "jagged", "blurry", "detail"],
        ),
        PainPoint(
            id="pp_006",
            category=PainPointCategory.MODEL,
            description="小型目标容易漏检，远距离或低分辨率图像中的小目标识别困难",
            severity=4,
            frequency=38,
            keywords=["small object", "miss detection", "tiny target", "resolution"],
        ),
        PainPoint(
            id="pp_007",
            category=PainPointCategory.MODEL,
            description="密集目标粘连，相邻目标边界难以区分",
            severity=4,
            frequency=36,
            keywords=["dense", "crowded", "adhesion", "separation", "instance"],
        ),
        PainPoint(
            id="pp_008",
            category=PainPointCategory.MODEL,
            description="模型计算效率低，难以在边缘设备或大规模场景下实时应用",
            severity=3,
            frequency=38,
            keywords=["efficiency", "speed", "real-time", "computation", "edge device"],
        ),
        # Task Issues
        PainPoint(
            id="pp_009",
            category=PainPointCategory.TASK,
            description="阴影与遮挡干扰，阴影导致目标边界误判和漏检",
            severity=4,
            frequency=32,
            keywords=["shadow", "occlusion", "shadow interference", "boundary error"],
        ),
        PainPoint(
            id="pp_010",
            category=PainPointCategory.TASK,
            description="不规则形状目标识别困难，复杂几何轮廓提取不准确",
            severity=4,
            frequency=30,
            keywords=["irregular shape", "complex geometry", "contour extraction"],
        ),
        PainPoint(
            id="pp_011",
            category=PainPointCategory.TASK,
            description="目标纹理与外观多样性导致特征不一致，影响识别准确率",
            severity=3,
            frequency=24,
            keywords=["texture", "diversity", "appearance", "feature inconsistency"],
        ),
        PainPoint(
            id="pp_012",
            category=PainPointCategory.TASK,
            description="非正射影像中的几何畸变，重投影导致目标形变",
            severity=3,
            frequency=20,
            keywords=["orthorectification", "geometric distortion", "projection"],
        ),
        # Emerging Challenges (2024+)
        PainPoint(
            id="pp_013",
            category=PainPointCategory.DATA,
            description="基础模型（如SAM、CLIP）在遥感特殊分布上的零样本/少样本适应困难，域间差距大",
            severity=4,
            frequency=38,
            keywords=["foundation model", "zero-shot", "prompt adaptation", "domain gap", "SAM"],
        ),
        PainPoint(
            id="pp_014",
            category=PainPointCategory.DATA,
            description="RGB、DSM、SAR、HSI等多源遥感数据的有效融合困难，不同模态的特征对齐复杂",
            severity=4,
            frequency=40,
            keywords=["multimodal fusion", "SAR optical", "feature alignment", "cross-modal", "hyperspectral"],
        ),
        PainPoint(
            id="pp_015",
            category=PainPointCategory.DATA,
            description="光学遥感数据常被云层遮挡，云检测、去除和被遮挡区域的数据补全困难",
            severity=3,
            frequency=32,
            keywords=["cloud removal", "cloud detection", "data gap", "optical imagery", "inpainting"],
        ),
        PainPoint(
            id="pp_016",
            category=PainPointCategory.TASK,
            description="多时相遥感数据的时间依赖关系建模困难，变化检测中时空配准与同步分析复杂",
            severity=4,
            frequency=35,
            keywords=["multi-temporal", "temporal dependency", "change detection", "time series", "spatiotemporal"],
        ),
        PainPoint(
            id="pp_017",
            category=PainPointCategory.MODEL,
            description="模型需适应从0.1m超高分辨率到30m中等分辨率的巨大差异，训练与测试分辨率失配导致性能下降",
            severity=3,
            frequency=28,
            keywords=["resolution transfer", "super-resolution", "scale shift", "cross-resolution", "multi-resolution"],
        ),
    ],
}


class PainPointDict:
    """Manager for research pain points dictionary."""
    
    def __init__(
        self,
        dict_path: Optional[Path] = None,
        llm: Optional[DeepSeekClient] = None,
        discipline_id: str = "remote_sensing",
    ):
        """
        Initialize pain point dictionary.
        
        Args:
            dict_path: Path to pain point dictionary JSON
            llm: LLM client for extracting new pain points
            discipline_id: Discipline identifier (remote_sensing, medical_imaging, computer_vision, nlp)
        """
        settings = get_settings()
        self.dict_path = dict_path or settings.painpoint_dict_path
        self.llm = llm
        self.discipline_id = discipline_id
        self.pain_points: dict[str, PainPoint] = {}
        
        # Load or initialize
        self._load_or_initialize()
    
    def _load_or_initialize(self) -> None:
        """Load existing dictionary or initialize with defaults for the discipline."""
        if self.dict_path.exists():
            self._load()
        else:
            # Initialize with default pain points for this discipline
            defaults = DEFAULT_PAIN_POINTS_BY_DISCIPLINE.get(self.discipline_id, [])
            for pp in defaults:
                self.pain_points[pp.id] = pp
            self._save()
            logger.info(f"Initialized pain point dictionary for {self.discipline_id} with {len(self.pain_points)} entries")
    
    def _load(self) -> None:
        """Load pain points from JSON file for the current discipline."""
        try:
            with open(self.dict_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Get pain points for the current discipline
            discipline_data = data.get(self.discipline_id, {})
            pain_points_list = discipline_data.get("pain_points", [])
            
            # If no data for this discipline, initialize with defaults
            if not pain_points_list:
                defaults = DEFAULT_PAIN_POINTS_BY_DISCIPLINE.get(self.discipline_id, [])
                for pp in defaults:
                    self.pain_points[pp.id] = pp
                self._save()
                logger.info(f"Initialized {self.discipline_id} with {len(self.pain_points)} default entries")
                return
            
            for item in pain_points_list:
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
            
            logger.info(f"Loaded {len(self.pain_points)} pain points for {self.discipline_id}")
            
        except Exception as e:
            logger.error(f"Error loading pain point dictionary: {e}")
            # Fallback to defaults
            defaults = DEFAULT_PAIN_POINTS_BY_DISCIPLINE.get(self.discipline_id, [])
            for pp in defaults:
                self.pain_points[pp.id] = pp
    
    def _save(self) -> None:
        """Save pain points to JSON file, preserving other disciplines."""
        self.dict_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load existing data if file exists
        data = {}
        if self.dict_path.exists():
            try:
                with open(self.dict_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load existing pain point dict: {e}")
        
        # Update current discipline's pain points
        data[self.discipline_id] = {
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
        """Get all pain points for the current discipline."""
        return list(self.pain_points.values())
    
    def get_by_category(self, category: PainPointCategory) -> list[PainPoint]:
        """Get pain points by category for the current discipline."""
        return [pp for pp in self.pain_points.values() if pp.category == category]
    
    def get_by_severity(self, min_severity: int = 4) -> list[PainPoint]:
        """Get pain points with minimum severity for the current discipline."""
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
        """Add a new pain point to the current discipline."""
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
        Extract pain points from paper abstracts using LLM for the current discipline.
        
        Args:
            abstracts: List of paper abstracts
            
        Returns:
            List of extracted PainPoint objects
        """
        if not self.llm:
            logger.warning("No LLM configured for pain point extraction")
            return []
        
        # Get discipline-specific prompt context
        discipline_contexts = {
            "remote_sensing": "遥感影像分析领域",
        }
        context = discipline_contexts.get(self.discipline_id, "研究领域")
        
        # Combine abstracts
        combined = "\n\n".join(f"Paper {i+1}:\n{abs}" for i, abs in enumerate(abstracts[:10]))
        
        prompt = f"""分析以下{context}的论文摘要，提取其中提到的研究挑战和未解决问题。

{combined}

请以JSON格式输出提取的痛点列表：
{{
  "pain_points": [
    {{
      "description": "痛点描述（中文，50-100字）",
      "category": "data/model/task",
      "severity": 1-5,
      "keywords": ["关键词1", "关键词2"]
    }}
  ]
}}"""
        
        messages = [
            Message(role="system", content=f"你是{context}的专家，擅长识别研究挑战。"),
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
                
                logger.info(f"Extracted {len(extracted)} pain points from papers for {self.discipline_id}")
                return extracted
                
        except Exception as e:
            logger.error(f"Error extracting pain points: {e}")
        
        return []
    
    def generate_for_direction(self, research_direction: str) -> list[PainPoint]:
        """
        使用 LLM 基于用户指定的研究方向动态生成痛点。
        
        结合内置痛点和 AI 生成的痛点，实现双重知识源策略。
        
        Args:
            research_direction: 用户输入的研究方向，如"医学图像中的肿瘤分割"
            
        Returns:
            List of AI-generated PainPoint objects (已去重并合并到字典中)
        """
        if not self.llm:
            logger.warning("No LLM configured for pain point generation")
            return []
        
        # 获取学科上下文
        discipline_contexts = {
            "remote_sensing": "遥感影像分析",
        }
        context = discipline_contexts.get(self.discipline_id, "研究领域")
        
        # 获取已有痛点描述用于去重
        existing_descriptions = [pp.description for pp in self.pain_points.values()]
        existing_text = "\n".join(f"- {d}" for d in existing_descriptions[:10])
        
        prompt = f"""你是{context}领域的资深研究者。请针对以下具体研究方向，生成5-8个该方向特有的研究痛点和挑战。

研究方向：{research_direction}

已有的通用痛点（请勿重复）：
{existing_text}

要求：
1. 痛点应该是该具体研究方向特有的，而非通用性痛点
2. 每个痛点描述需具体且可操作（50-100字）
3. 痛点应涵盖数据(data)、模型(model)、任务(task)三个维度

请以JSON格式输出：
{{
  "pain_points": [
    {{
      "description": "痛点描述（中文，50-100字）",
      "category": "data/model/task",
      "severity": 1-5,
      "keywords": ["关键词1", "关键词2", "关键词3"]
    }}
  ]
}}"""
        
        messages = [
            Message(role="system", content=f"你是{context}领域的专家，擅长识别特定研究方向的技术挑战和痛点。"),
            Message(role="user", content=prompt),
        ]
        
        try:
            response = self.llm.chat(messages, temperature=0.5)
            
            # Parse response
            import re
            json_match = re.search(r'\{[\s\S]*\}', response.content)
            if json_match:
                data = json.loads(json_match.group())
                
                generated = []
                for item in data.get("pain_points", []):
                    description = item.get("description", "")
                    # 去重检查：与已有痛点的描述不能过于相似
                    if any(desc in description or description in desc for desc in existing_descriptions):
                        continue
                    
                    pp = PainPoint(
                        id=f"pp_ai_{uuid.uuid4().hex[:8]}",
                        category=PainPointCategory(item.get("category", "model")),
                        description=description,
                        severity=item.get("severity", 3),
                        frequency=1,
                        keywords=item.get("keywords", []),
                        source_papers=[],
                    )
                    # 添加到字典中（不持久化AI生成的痛点）
                    self.pain_points[pp.id] = pp
                    generated.append(pp)
                
                logger.info(f"AI generated {len(generated)} pain points for direction: {research_direction}")
                return generated
                
        except Exception as e:
            logger.error(f"Error generating pain points for direction: {e}")
        
        return []
    
    def get_stats(self) -> dict:
        """Get statistics about the pain point dictionary for the current discipline."""
        by_category = {}
        for cat in PainPointCategory:
            by_category[cat.value] = len(self.get_by_category(cat))
        
        return {
            "total": len(self.pain_points),
            "by_category": by_category,
            "avg_severity": sum(pp.severity for pp in self.pain_points.values()) / len(self.pain_points) if self.pain_points else 0,
        }
