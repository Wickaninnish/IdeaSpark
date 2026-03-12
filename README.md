# FARS - Framework for Automated Research in Sensing

遥感建筑物提取领域的自动化研究系统，基于**迭代式多 Agent 协作**，覆盖从想法生成到论文写作的完整研究流程。

## 快速开始

```bash
# 1. 安装
poetry install && poetry shell
# 或: pip install -r requirements.txt && pip install -e .

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY 和 TAVILY_API_KEY

# 3. 初始化知识库（仅首次）
fars init --limit 50

# 4. 运行完整流程
fars run --max-iterations 5              # 阶段一+二：构思→实验方案，然后暂停
# ... 用户自行完成实验训练 ...
fars upload-results experiments/<workdir>/results_template.json   # 阶段三：上传结果
fars resume <workdir>                    # 阶段四：生成中英文论文
```

## 四阶段工作流

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│  阶段一                    阶段二                阶段三        阶段四              │
│  迭代构思                  实验规划              用户实验      论文生成+反思迭代   │
│                                                                                   │
│  ┌─────────┐              ┌─────────┐           ┌────────┐   ┌──────────┐        │
│  │选择痛点 │──→ ... ──→  │生成方案 │──暂停──→  │完成实验│──→│生成论文  │        │
│  │生成想法 │   迭代循环   │代码脚手架│  等待用户  │上传结果│   │质量评估  │        │
│  │学术评审 │              │结果模板 │           └────────┘   └────┬─────┘        │
│  └─────────┘              └─────────┘                ↑            │              │
│       ↑                                             │            ↓              │
│       └──── 评分不足，继续迭代                        │      ┌──────────┐        │
│                                                     │      │实验不足？│        │
│                                                     │      └────┬─────┘        │
│                                                     │     是 ↙     ↘ 否        │
│                                                     │   补充实验     完成       │
│                                                     └────────┘                  │
└───────────────────────────────────────────────────────────────────────────────────┘
      fars run                                 fars upload-results   fars resume
      (自动执行阶段一+二)                         (上传结果)         (生成论文)
```

### 阶段一+二：构思与规划（自动）

```bash
fars run --max-iterations 5 --score-threshold 4.0
```

系统自动执行：选择痛点 → 检索论文 → 生成想法 → 新颖性检查 → 学术评审 → 代码可行性 → 决策循环

当想法通过评审后，自动生成实验方案并暂停，输出目录：

```
experiments/<timestamp>_<idea_id>/
├── experiment_plan.md       # 详细实验方案（数据集、Baseline、训练配置、消融设计）
├── model_scaffold.py        # PyTorch 模型代码框架
├── proposal.md              # 研究提案
└── results_template.json    # 结果模板（预填充 Baseline、指标、图表配置）
```

### 阶段三：用户实验（手动）

1. 根据 `experiment_plan.md` 和 `model_scaffold.py` 完成实验
2. 在 `results_template.json` 中填入实验数据和图表文件名：

```json
{
  "metrics": {
    "proposed_method": { "IoU": 92.5, "F1": 95.1, "Boundary_IoU": 78.3 },
    "U-Net": { "IoU": 89.5, "F1": 93.2, "Boundary_IoU": 72.1 },
    "DeepLabV3+": { "IoU": 90.2, "F1": 93.8, "Boundary_IoU": 74.5 }
  },
  "ablation_results": {
    "A1: w/o Boundary Loss": { "IoU": 90.7, "Boundary_IoU": 73.5 },
    "A2: Ours Full": { "IoU": 92.5, "Boundary_IoU": 78.3 }
  },
  "figures": {
    "fig_architecture": { "filename": "figures/arch.pdf", "caption": "..." },
    "fig_qualitative": { "filename": "figures/qual.pdf", "caption": "..." }
  }
}
```

3. 上传结果：

```bash
fars upload-results experiments/<workdir>/results_template.json
```

### 阶段四：论文生成 + 反思迭代（自动）

```bash
fars resume <workdir>
```

系统自动执行：解析结果 → 分节生成论文（2 轮迭代）→ **论文质量评估** → 翻译为中文

**论文反思迭代**：系统会自动评估生成的论文质量，检查：
- Baseline 对比是否充分（推荐 4+ 个）
- 消融实验是否完整（覆盖所有关键组件）
- 结果是否具有统计显著性

如果发现实验不足，系统会自动生成补充实验方案，工作流暂停等待用户完成补充实验后继续。最多 2 轮反思迭代。

最终输出：

```
experiments/<workdir>/
├── paper.tex          # IEEE TGRS 格式英文论文（自动插入图表和表格）
├── paper_cn.tex       # 中文 LaTeX 论文
└── ...
```

## 核心功能

| 功能 | 说明 |
|------|------|
| **知识库构建** | 自动从 Semantic Scholar / Tavily 检索论文，支持 PDF 解析 |
| **技术迁移** | 15+ 种跨领域迁移模式（NLP、医学影像、生成模型、GNN、基础模型） |
| **多智能体协作** | 5 个 Agent：构思、评审、可行性检查、实验规划、论文写作 |
| **智能图表配置** | 自动生成 4 张论文图表的详细 caption（架构图、模块图、对比图、消融图） |
| **中英双语输出** | 英文论文自动翻译为中文 LaTeX |
| **论文反思迭代** | 自动评估论文质量，发现实验不足时生成补充方案（最多 2 轮） |
| **人机交互** | 工作流暂停/恢复机制，支持断点续传 |

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| LLM | DeepSeek-R1 |
| 工作流编排 | LangGraph |
| 向量数据库 | ChromaDB |
| Embedding | all-MiniLM-L6-v2 |
| 论文检索 | Tavily API / Semantic Scholar API |

## 常用命令

```bash
fars init --limit 50                    # 初始化知识库
fars run --max-iterations 5             # 启动工作流（阶段一+二）
fars upload-results <path>              # 上传实验结果
fars resume <workdir>                   # 恢复工作流（阶段四）
fars status                             # 查看系统状态
fars list-painpoints                    # 查看 12 个内置遥感痛点
fars list-patterns                      # 查看 15+ 种技术迁移模式
```

## 环境配置

### 环境要求

- Python 3.11+
- DeepSeek API Key
- Tavily API Key（推荐）或 Semantic Scholar API Key

### 安装

**Poetry（推荐）**

```bash
poetry install
poetry shell
```

**Conda/Pip**

```bash
conda create -n fars python=3.11 -y
conda activate fars
pip install -r requirements.txt
pip install -e .
```

### 配置文件

```bash
cp .env.example .env
```

编辑 `.env`：

```bash
DEEPSEEK_API_KEY=your_deepseek_api_key
TAVILY_API_KEY=your_tavily_api_key        # 推荐，免费 1000 请求/月
PAPER_SEARCH_PROVIDER=auto                # auto/tavily/semantic_scholar
```

## 项目结构

```
src/fars/
├── agents/                  # 5 个智能体（构思、评审、可行性、规划、写作）
├── graph/                   # LangGraph 工作流定义
├── knowledge/               # 知识库（向量存储、痛点词典、爬虫）
├── llm/                     # DeepSeek 客户端
├── output/                  # 输出生成（提案、代码框架、LaTeX 模板）
├── tools/                   # 工具（论文检索、技术迁移库、结果解析）
├── pipeline/                # 流程编排与检查点管理
└── __main__.py              # CLI 入口
```

## 内置资源

**技术迁移模式**

| 来源领域 | 迁移技术 |
|----------|----------|
| NLP | Transformer 自注意力、Prompt Learning、掩码预训练 |
| 医学影像 | U-Net、Attention U-Net、边界感知损失 |
| 生成模型 | Diffusion Models、GAN Refinement、VAE |
| 视频理解 | 时序注意力、光流引导 |
| GNN | 图神经网络、图注意力 |
| 基础模型 | SAM、CLIP、Mamba/SSM |

**遥感数据集**

| 数据集 | 分辨率 | 来源 |
|--------|--------|------|
| WHU Building Dataset | 0.3m | 航空 |
| Massachusetts Buildings | 1.0m | 航空 |
| Inria Aerial Image Labeling | 0.3m | 航空 |
| SpaceNet Buildings V2 | 0.3-0.5m | 卫星 |
| LoveDA | 0.3m | 卫星/航空 |
| AIRS | 0.075m | 航空 |

## License

MIT
