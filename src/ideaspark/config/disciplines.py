"""学科配置模块 - 定义各学科的元数据、期刊列表、搜索策略等"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class DisciplineConfig:
    """学科配置"""
    id: str                          # 学科标识符
    name: str                        # 中文名称
    name_en: str                     # 英文名称
    description: str                 # 学科描述
    target_venues: list[str]         # 目标期刊/会议
    search_keywords: list[str]       # 知识库搜索关键词
    pain_point_focus: str            # 痛点关注方向描述
    evaluation_focus: str            # 评估重点描述
    domain_constraints: str          # 领域约束描述（用于提示词）
    example_research_directions: list[str]  # 示例研究方向
    typical_frameworks: list[str] = field(default_factory=list)  # 常用框架
    typical_metrics: list[str] = field(default_factory=list)      # 常用指标
    reference_modules: dict[str, list[str]] = field(default_factory=dict)  # 参考代码模块
    backbone_term: str = ""                                        # 骨干术语
    advantage_keyword_map: list[tuple[list[str], str]] = field(default_factory=list)  # 痛点关键词→优势描述
    default_advantage: str = ""                                    # 默认优势兜底描述


# 预设学科
DISCIPLINES: dict[str, DisciplineConfig] = {
    "remote_sensing": DisciplineConfig(
        id="remote_sensing",
        name="遥感与深度学习",
        name_en="Remote Sensing and Deep Learning",
        description="基于深度学习的遥感影像分析，包括目标检测、语义分割、变化检测和场景理解",
        target_venues=["IEEE TGRS", "ISPRS Journal of Photogrammetry and Remote Sensing", "Remote Sensing of Environment", "IEEE GRSL", "IEEE JSTARS", "CVPR", "ICCV", "ECCV", "ICLR", "AAAI", "NeurIPS", "IGARSS"],
        search_keywords=["remote sensing", "satellite imagery", "aerial image", "earth observation", "vision transformer", "foundation model", "segment anything", "multimodal remote sensing", "SAR optical fusion", "hyperspectral", "multi-temporal", "change detection", "building extraction", "semantic segmentation", "object detection", "land cover classification", "UAV imagery", "LiDAR point cloud"],
        pain_point_focus="遥感影像处理中的关键技术挑战，如多尺度目标、域适应、边界精度等",
        evaluation_focus="空间分辨率适配性、跨区域泛化能力、计算效率、边界质量",
        domain_constraints="图像分辨率通常在0.3m到2.0m之间；需要考虑不同城市/区域的泛化性能；训练数据通常切割为512×512或256×256的图块；边界质量是关键评价维度",
        example_research_directions=["建筑物提取", "变化检测", "地物分类", "目标检测", "基础模型遥感适应", "多模态数据融合", "高分辨率实时分割", "多时相时空关联建模", "UAV与卫星跨平台泛化", "遥感视觉-语言模型应用"],
        typical_frameworks=["PyTorch", "PyTorch Lightning", "MMSegmentation", "MMDetection", "MMRotate", "segmentation_models.pytorch", "timm (pytorch-image-models)", "transformers (Hugging Face)", "diffusers", "torchvision", "Rasterio", "GDAL"],
        typical_metrics=["IoU", "mIoU", "F1-Score", "Boundary IoU", "OA", "Hausdorff Distance", "Precision", "Recall", "mAP", "RMSE"],
        reference_modules={
            "segmentation": ["mmseg.models.backbones", "mmseg.models.decode_heads", "segmentation_models_pytorch.Unet", "segmentation_models_pytorch.DeepLabV3Plus", "mmseg.models.segmentors"],
            "transformers": ["torch.nn.TransformerEncoder", "transformers.models.swin.SwinModel", "timm.models.vision_transformer", "timm.models.swin_transformer", "transformers.SegformerForSemanticSegmentation"],
            "diffusion": ["diffusers.DDPMScheduler", "diffusers.UNet2DModel", "diffusers.DiffusionPipeline"],
            "attention": ["torch.nn.functional.scaled_dot_product_attention", "einops.rearrange"],
            "foundation_models": ["segment_anything", "transformers.CLIPModel", "transformers.AutoModel"],
            "detection": ["mmdet.models.detectors", "mmrotate.models.detectors"],
        },
        backbone_term="骨干网络",
        advantage_keyword_map=[
            (["阴影", "shadow", "遮挡", "occlusion"], "遮挡区域处理"),
            (["边界", "boundary", "边缘", "edge", "轮廓"], "边界精细化"),
            (["密集", "dense", "相邻", "adjacent", "粘连"], "密集目标分割"),
            (["尺度", "scale", "多尺度", "multi-scale", "大小"], "多尺度目标捕捉"),
            (["小样本", "few-shot", "少量", "标注稀少"], "少量标注下的快速适应"),
            (["形状", "shape", "不规则", "irregular"], "不规则形状恢复"),
            (["背景", "background", "噪声", "noise"], "复杂背景抑制"),
            (["泛化", "generalization", "domain", "跨域"], "跨域泛化能力"),
            (["效率", "efficiency", "实时", "real-time"], "推理效率提升"),
            (["基础模型", "foundation model", "预训练", "pretrained", "prompt"], "零样本/少样本泛化"),
            (["多模态", "multimodal", "fusion", "SAR", "DSM", "LiDAR"], "多源数据融合"),
            (["云", "cloud", "cloud removal", "缺失", "gap"], "数据质量增强"),
            (["时间", "temporal", "变化", "multi-temporal", "时序"], "时序变化捕捉"),
            (["分辨率", "resolution", "高分", "超分辨", "super-resolution"], "分辨率自适应"),
        ],
        default_advantage="复杂场景下的目标处理",
    ),
}


def get_discipline(discipline_id: str) -> DisciplineConfig:
    """获取学科配置"""
    if discipline_id not in DISCIPLINES:
        raise ValueError(f"未知学科: {discipline_id}，可选: {list(DISCIPLINES.keys())}")
    return DISCIPLINES[discipline_id]


def get_all_disciplines() -> dict[str, DisciplineConfig]:
    """获取所有学科配置"""
    return DISCIPLINES


def get_discipline_choices() -> list[dict]:
    """获取学科选择列表（用于UI下拉框）"""
    return [{"value": d.id, "label": d.name} for d in DISCIPLINES.values()]


def _get_disciplines_path() -> Path:
    """获取学科配置文件路径。"""
    try:
        from ideaspark.config.settings import get_settings
        settings = get_settings()
        return settings.disciplines_path
    except Exception as e:
        logger.debug(f"Failed to get disciplines path from settings, using fallback: {e}")
        # Fallback to default path
        return Path(__file__).parent.parent.parent.parent / "data" / "disciplines.json"


def _discipline_to_dict(config: DisciplineConfig) -> dict:
    """将 DisciplineConfig 转换为字典。"""
    # 将 advantage_keyword_map 从 list[tuple[list[str], str]] 转换为 list[list]
    advantage_keyword_map_serialized = [
        [keywords, description] for keywords, description in config.advantage_keyword_map
    ]
    return {
        "id": config.id,
        "name": config.name,
        "name_en": config.name_en,
        "description": config.description,
        "target_venues": config.target_venues,
        "search_keywords": config.search_keywords,
        "pain_point_focus": config.pain_point_focus,
        "evaluation_focus": config.evaluation_focus,
        "domain_constraints": config.domain_constraints,
        "example_research_directions": config.example_research_directions,
        "typical_frameworks": config.typical_frameworks,
        "typical_metrics": config.typical_metrics,
        "reference_modules": config.reference_modules,
        "backbone_term": config.backbone_term,
        "advantage_keyword_map": advantage_keyword_map_serialized,
        "default_advantage": config.default_advantage,
    }


def _dict_to_discipline(data: dict) -> DisciplineConfig:
    """将字典转换为 DisciplineConfig。"""
    # 将 advantage_keyword_map 从 list[list] 转换回 list[tuple[list[str], str]]
    advantage_keyword_map_raw = data.get("advantage_keyword_map", [])
    advantage_keyword_map = [
        (keywords, description) for keywords, description in advantage_keyword_map_raw
    ]
    return DisciplineConfig(
        id=data["id"],
        name=data["name"],
        name_en=data["name_en"],
        description=data["description"],
        target_venues=data["target_venues"],
        search_keywords=data["search_keywords"],
        pain_point_focus=data["pain_point_focus"],
        evaluation_focus=data["evaluation_focus"],
        domain_constraints=data["domain_constraints"],
        example_research_directions=data["example_research_directions"],
        typical_frameworks=data.get("typical_frameworks", []),
        typical_metrics=data.get("typical_metrics", []),
        reference_modules=data.get("reference_modules", {}),
        backbone_term=data.get("backbone_term", ""),
        advantage_keyword_map=advantage_keyword_map,
        default_advantage=data.get("default_advantage", ""),
    )


def _load_disciplines_from_json() -> Optional[dict[str, DisciplineConfig]]:
    """从 JSON 文件加载学科配置。
    
    Returns:
        加载成功的学科配置字典，失败则返回 None
    """
    json_path = _get_disciplines_path()
    if not json_path.exists():
        return None
    
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        disciplines = {}
        for discipline_id, config_data in data.items():
            disciplines[discipline_id] = _dict_to_discipline(config_data)
        
        return disciplines
    except Exception as e:
        logger.warning(f"Failed to load disciplines from JSON {json_path}: {e}")
        return None


def _save_disciplines_to_json(disciplines: dict[str, DisciplineConfig]) -> None:
    """将学科配置保存到 JSON 文件。
    
    Args:
        disciplines: 学科配置字典
    """
    json_path = _get_disciplines_path()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    
    data = {}
    for discipline_id, config in disciplines.items():
        data[discipline_id] = _discipline_to_dict(config)
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_discipline(discipline_id: str, config: DisciplineConfig) -> None:
    """保存单个学科配置到 JSON 文件。
    
    Args:
        discipline_id: 学科标识符
        config: 学科配置对象
    """
    global DISCIPLINES
    DISCIPLINES[discipline_id] = config
    _save_disciplines_to_json(DISCIPLINES)


def reload_disciplines() -> dict[str, DisciplineConfig]:
    """重新从 JSON 加载学科配置。
    
    Returns:
        加载后的学科配置字典
    """
    global DISCIPLINES
    loaded = _load_disciplines_from_json()
    if loaded is not None:
        DISCIPLINES = loaded
    return DISCIPLINES


# 模块初始化：尝试从 JSON 加载，失败则使用默认值并保存 JSON
_loaded_disciplines = _load_disciplines_from_json()
if _loaded_disciplines is not None:
    DISCIPLINES = _loaded_disciplines
else:
    # 使用默认值，并保存到 JSON
    _save_disciplines_to_json(DISCIPLINES)
