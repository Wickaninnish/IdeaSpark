"""Research proposal generator."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader

from fars.config.settings import get_settings
from fars.models import CodeFeasibility, IdeaProposal, ReviewResult

logger = logging.getLogger(__name__)


# Default template if file not found
DEFAULT_TEMPLATE = """# {{ idea.title }}

## 1. 研究背景与动�?

### 1.1 研究痛点
{{ idea.painpoint }}

### 1.2 现有方法局限�?
当前建筑物提取方法在处理该问题时存在以下不足�?
- 传统方法难以有效解决该痛�?
- 深度学习方法虽有进展，但仍有改进空间

## 2. 核心创新�?

### 2.1 技术迁移路�?
- **来源领域**: {{ idea.source_domain }}
- **迁移技�?*: {{ idea.transferred_method }}

### 2.2 理论假设
{{ idea.hypothesis }}

### 2.3 核心模块
{% for component in idea.key_components %}
- {{ component }}
{% endfor %}

## 3. 方法�?

### 3.1 整体架构
本方法采�?{{ idea.transferred_method }} 技术，通过以下步骤解决 {{ idea.painpoint[:30] }}... 问题�?

1. **特征提取阶段**: 使用预训练骨干网络提取多尺度特征
2. **核心处理阶段**: 应用迁移�?{{ idea.transferred_method }} 模块
3. **输出精化阶段**: 生成最终建筑物分割结果

### 3.2 技术细�?
{{ feasibility.implementation_sketch if feasibility else '待进一步设�? }}

## 4. 实验设计

### 4.1 数据�?
- **训练�?*: WHU Building Dataset
- **验证�?*: Massachusetts Buildings Dataset
- **测试�?*: Inria Aerial Image Labeling Dataset

### 4.2 基线方法
- U-Net
- DeepLabV3+
- HRNet
- SegFormer

### 4.3 评估指标
- IoU (Intersection over Union)
- F1-Score
- Boundary IoU
- Precision / Recall

## 5. 预期贡献

### 5.1 预期效果
{{ idea.expected_gain }}

### 5.2 学术贡献
- 首次�?{{ idea.transferred_method }} 应用于遥感建筑物提取任务
- 为解�?{{ idea.painpoint[:30] }}... 问题提供新思路
- 可推广到其他遥感目标提取任务

{% if review %}
## 6. 审稿意见

### 6.1 评分
| 维度 | 分数 |
|------|------|
| 新颖�?| {{ review.novelty_score }}/5 |
| 可行�?| {{ review.feasibility_score }}/5 |
| 影响�?| {{ review.impact_score }}/5 |
| 实验�?| {{ review.experiment_score }}/5 |
| **总分** | **{{ "%.2f"|format(review.overall_score) }}/5** |

### 6.2 优点
{% for strength in review.strengths %}
- {{ strength }}
{% endfor %}

### 6.3 待改�?
{% for weakness in review.weaknesses %}
- {{ weakness }}
{% endfor %}

### 6.4 建议
{% for suggestion in review.suggestions %}
- {{ suggestion }}
{% endfor %}
{% endif %}

## 7. 参考文�?

{% for paper in retrieved_papers[:5] %}
{% if paper.metadata %}
[{{ loop.index }}] {{ paper.metadata.title }} ({{ paper.metadata.venue }}, {{ paper.metadata.year }})
{% endif %}
{% endfor %}

---

*Generated at {{ timestamp }} by FARS Ideation Agent*
"""


class ProposalGenerator:
    """Generator for research proposal documents."""
    
    def __init__(self, template_dir: Optional[Path] = None):
        """
        Initialize proposal generator.
        
        Args:
            template_dir: Directory containing Jinja2 templates
        """
        settings = get_settings()
        template_dir = template_dir or (
            Path(__file__).parent / "templates"
        )
        
        self.template_dir = template_dir
        
        # Try to load template from file, fallback to default
        try:
            self.env = Environment(
                loader=FileSystemLoader(str(template_dir)),
                trim_blocks=True,
                lstrip_blocks=True,
            )
            self.template = self.env.get_template("proposal.md.jinja")
        except Exception:
            logger.warning("Using default template")
            from jinja2 import Template
            self.template = Template(DEFAULT_TEMPLATE)
    
    def generate(
        self,
        idea: IdeaProposal,
        review: Optional[ReviewResult] = None,
        feasibility: Optional[CodeFeasibility] = None,
        retrieved_papers: Optional[list[dict]] = None,
    ) -> str:
        """
        Generate a research proposal.
        
        Args:
            idea: The research idea
            review: Optional review result
            feasibility: Optional feasibility assessment
            retrieved_papers: Optional list of retrieved papers
            
        Returns:
            Markdown string of the proposal
        """
        return self.template.render(
            idea=idea,
            review=review,
            feasibility=feasibility,
            retrieved_papers=retrieved_papers or [],
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
    
    def save(
        self,
        proposal: str,
        output_dir: Path,
        filename: str = "proposal.md",
    ) -> Path:
        """
        Save proposal to file.
        
        Args:
            proposal: Proposal markdown content
            output_dir: Output directory
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / filename
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(proposal)
        
        logger.info(f"Saved proposal to: {output_path}")
        return output_path
