# 🔬 IdeaSpark

> **AI 驱动的遥感深度学习研究创意引擎**
>
> 基于迭代式多 Agent 协作，自动生成研究想法、规划实验、生成代码脚手架

[![Version 1.3](https://img.shields.io/badge/version-1.3-brightgreen.svg)](https://github.com/Wickaninnish/IdeaSpark/releases)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/workflow-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![DeepSeek](https://img.shields.io/badge/LLM-DeepSeek--R1-green.svg)](https://platform.deepseek.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

灵感致敬：[AI-Scientist](https://github.com/SakanaAI/AI-Scientist) · [AI-Researcher](https://github.com/eic-ut/AI-Researcher)

---

## 目录

- [项目介绍](#项目介绍)
- [快速开始](#快速开始)
- [环境安装](#环境安装)
- [API 配置](#api-配置)
- [API 申请指南](#api-申请指南)
- [使用指南](#使用指南)
- [项目实现原理](#项目实现原理)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [内置资源](#内置资源)
- [注意事项与常见问题](#注意事项与常见问题)
- [更新日志](#更新日志)

---

## 项目介绍

### 这是什么？

IdeaSpark 是一套**面向遥感与深度学习领域**的 AI 辅助研究系统。如果你正在从事遥感深度学习研究，经常为"下一步做什么方向"犯愁，IdeaSpark 就是来帮你解决这个问题的。

系统会自动：
1. 从已知的遥感领域研究痛点中选择攻关方向
2. 检索并分析最新相关论文（Semantic Scholar / Tavily）
3. 借鉴 NLP、医学影像、生成模型等跨领域技术，**创造性地提出新研究想法**
4. 多个 AI 评审 Agent 对想法进行新颖性检查、学术评审、代码可行性判断
5. 自动生成完整的**实验方案、研究提案和 PyTorch 代码脚手架**
6. 支持断点续传，工作流可以随时暂停和恢复

### 核心特性

| 特性 | 说明 |
|------|------|
| **多 Agent 协作** | 6 个专业 Agent 分工协作：构思 → 趋势分析 → 新颖性检查 → 学术评审 → 代码可行性 → 实验规划 |
| **Agentic Search** | Agent 自主调用 11 种搜索工具，智能选择最优检索策略 |
| **跨领域技术迁移** | 内置 20+ 种迁移模式，涵盖 NLP、医学影像、GNN、基础模型、SSM 等 |
| **多源论文检索** | 支持 Semantic Scholar、OpenAlex、arXiv、Tavily、DuckDuckGo 多源自动降级 |
| **自增长研究记忆** | 自动积累想法、评审、失败路径等研究记忆，避免重复探索 |
| **知识库驱动** | ChromaDB 向量数据库 + 混合检索（语义 + 关键词） |
| **研究验证系统** | 基于证据的多轮验证流水线，从断言提取→证据搜索→置信度评估→定向改进，替代传统 LLM 打分 |
| **迭代优化** | 想法评分不达标时自动细化迭代，直到质量过关 |
| **断点续传** | 工作流任意节点都可保存状态，随时恢复 |
| **图形界面** | 内置 NiceGUI 网页 GUI，操作更直观 |
| **动态知识更新** | 支持从最新综述论文自动提取并更新知识库 |
| **零配置可用** | 仅需 DeepSeek API Key 即可运行，其余工具均有免费降级方案 |

### 解决的问题

- 研究选题难：自动结合领域痛点和最新论文，生成有意义的研究方向
- 想法缺新颖性：通过向量检索和 LLM 新颖性检查，避免重复他人工作
- 从想法到实验跨度大：自动生成详细实验方案和可运行的代码脚手架
- 跨领域知识壁垒：系统内置了从多个领域迁移到遥感的方法库

### 目标用户

- 遥感深度学习方向的研究生、科研人员
- 正在寻找新研究方向的从业者
- 希望了解 AI 辅助科研工作流的开发者

---

## 快速开始

```bash
# 1. 克隆项目
git clone https://github.com/Wickaninnish/IdeaSpark.git
cd IdeaSpark

# 2. 安装依赖
pip install -r requirements.txt
pip install -e .

# 3. 配置 API Key
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY（必填）和 TAVILY_API_KEY（推荐）

# 4. 初始化知识库（首次运行必须）
ideaspark init --limit 50

# 5. 启动研究工作流
ideaspark run --max-iterations 5

# 或者启动图形界面
python run_gui.py
```

---

## 环境安装

### 系统要求

- Python **3.11+**
- 网络连接（用于 API 调用和论文检索）
- 磁盘空间：至少 1GB（向量数据库和论文缓存）

### 方式一：Pip 安装（推荐）

```bash
# 创建虚拟环境
conda create -n ideaspark python=3.11 -y
conda activate ideaspark

# 安装依赖
pip install -r requirements.txt
pip install -e .
```

### 方式二：Poetry 安装

```bash
# 安装 Poetry（如未安装）
pip install poetry

# 安装项目依赖
poetry install
poetry shell
```

### 验证安装

```bash
ideaspark --help
```

看到帮助信息说明安装成功。

---

## API 配置

复制配置模板文件：

```bash
cp .env.example .env
```

用文本编辑器打开 `.env` 文件并填写以下内容：

```bash
# ============================================
# 必填：DeepSeek API（核心 LLM）
# ============================================
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-v4-pro

# ============================================
# 推荐填写：Tavily（论文搜索，免费 1000 次/月）
# ============================================
TAVILY_API_KEY=tvly-xxxxxxxxxxxxxxxxxxxxxxxx

# ============================================
# 可选：Semantic Scholar（不填则使用公共 API，有限速）
# ============================================
SEMANTIC_SCHOLAR_API_KEY=

# ============================================
# 论文搜索策略
# auto     = 优先用 Tavily（若已配置），否则用 Semantic Scholar
# tavily   = 只用 Tavily
# semantic_scholar = 只用 Semantic Scholar
# ============================================
PAPER_SEARCH_PROVIDER=auto

# ============================================
# 数据库路径（一般不需要修改）
# ============================================
CHROMA_PERSIST_DIR=./data/vectordb
EMBEDDING_MODEL=all-MiniLM-L6-v2

# ============================================
# 研究配置
# ============================================
RESEARCH_DOMAIN=遥感图像解译
MAX_ITERATIONS=10
SCORE_THRESHOLD=4.0

# ============================================
# 日志配置
# ============================================
LOG_LEVEL=INFO
LOG_DIR=./logs
```

### 配置优先级说明

- `DEEPSEEK_API_KEY`：**必填**，没有这个什么都跑不了
- `TAVILY_API_KEY`：**强烈推荐**，论文搜索效果更好，免费额度足够日常使用
- `SEMANTIC_SCHOLAR_API_KEY`：可选，不填就用公共 API，速率限制约 100 请求/5分钟

---

## API 申请指南

### DeepSeek API Key 申请

DeepSeek 是整个系统的核心 LLM，**必须申请**。

1. 访问 [DeepSeek 开放平台](https://platform.deepseek.com/)
2. 点击右上角「注册」，使用邮箱或手机号注册账号
3. 完成邮箱验证后登录
4. 点击左侧菜单「API Keys」→「创建 API Key」
5. 给 Key 起个名字（如 `ideaspark`），点击确定
6. **复制生成的 Key**（只显示一次，务必保存）
7. 将 Key 填入 `.env` 中的 `DEEPSEEK_API_KEY=` 后面

> 💡 提示：DeepSeek 新用户有免费额度，`deepseek-v4-pro` 模型效果最好，推理能力强。

---

### Tavily API Key 申请

Tavily 提供论文和学术内容搜索，免费套餐每月 1000 次请求，日常研究够用。

1. 访问 [Tavily 官网](https://tavily.com/)
2. 点击「Get Started」或「Sign Up」注册账号
3. 使用 Google 账号或邮箱注册（Google 账号最方便）
4. 登录后进入 Dashboard
5. 找到「API Keys」区域，复制已生成的 API Key（格式为 `tvly-xxx...`）
6. 如未自动生成，点击「Generate API Key」
7. 将 Key 填入 `.env` 中的 `TAVILY_API_KEY=` 后面

> 💡 提示：免费套餐每月 1000 次搜索，基本满足使用需求。如果用量较大可升级付费套餐。

---

### Semantic Scholar API Key 申请（可选）

不配置也能用，但配置后可以获得更高的请求速率限制。

1. 访问 [Semantic Scholar API 页面](https://www.semanticscholar.org/product/api)
2. 点击「Get Started」→「Request API Key」
3. 填写表单：
   - 姓名和邮箱
   - 使用目的（如：Academic Research / AI Research Tool Development）
   - 预计每天请求量
4. 提交申请，等待邮件通知（通常 1-3 个工作日）
5. 收到邮件后，Key 会直接附在邮件中
6. 将 Key 填入 `.env` 中的 `SEMANTIC_SCHOLAR_API_KEY=` 后面

> 💡 提示：不申请也没关系，系统会使用公共 API，只是有速率限制。如果遇到 429 错误，稍等几分钟重试即可。

---

## 使用指南

### 命令行界面

```bash
# 初始化知识库（首次运行必须执行）
ideaspark init --limit 50

# 启动研究工作流
ideaspark run
ideaspark run --max-iterations 5          # 最多迭代 5 次
ideaspark run --score-threshold 4.0       # 最低评分阈值 4.0/5.0

# 上传实验结果（完成实际实验后）
ideaspark upload-results experiments/<工作目录>/results_template.json

# 查看系统状态
ideaspark status

# 查看内置遥感痛点列表
ideaspark list-painpoints

# 查看技术迁移模式
ideaspark list-patterns

# 从综述论文更新知识库
ideaspark update-knowledge --limit 10
```

### 图形界面

```bash
python run_gui.py
```

浏览器会自动打开 `http://localhost:8080`，界面包含：
- **首页**：输入研究方向，配置参数
- **进度页**：实时查看工作流执行进度
- **结果页**：浏览和下载研究产出
- **设置页**：在界面中直接配置 API Key 等参数

### 完整研究流程

```
阶段一：AI 构思（自动）
  └── 选择痛点 → 检索论文 → 生成想法 → 新颖性检查 → 学术评审
       └── [若评分不足] → 细化想法 → 重新评审
       └── [若评分达标] → 代码可行性检查 → 决策
            ├── [继续迭代] → 选择新痛点...
            └── [确认想法] → 进入阶段二

阶段二：实验规划（自动）
  └── 规划实验 → 生成研究提案 → 生成代码脚手架

阶段三：用户实验（手动）
  └── 按照 experiment_plan.md 做实验
      └── 填写 results_template.json 中的实验数据
          └── ideaspark upload-results <path>

输出文件：
experiments/<timestamp>_<idea_id>/
├── proposal.md             # 研究提案（中英文）
├── experiment_plan.md      # 详细实验方案
├── experiment_plan.json    # 实验配置（JSON格式）
├── model_scaffold.py       # PyTorch 模型代码框架
├── results_template.json   # 实验结果填写模板
└── workflow_logs.txt       # 执行日志
```

---

## 项目实现原理

### 整体架构

IdeaSpark 采用 **LangGraph 状态机工作流** + **多 Agent 分工** 的架构，所有 Agent 共享一个 `ResearchState`（研究状态对象），通过节点（Node）和边（Edge）定义执行顺序和条件跳转。

```
用户输入
   │
   ▼
[LangGraph 工作流]
   │
   ├─ select_painpoint      ← 从 12 个遥感痛点中智能选择
   ├─ retrieve_papers        ← 检索相关论文，存入向量库
   ├─ generate_idea          ← IdeationAgent 生成研究想法
   │
   ├─ [Level 0] funnel_recall   ← 召回相关先验知识
   ├─ [Level 0] screen_idea     ← 初步筛选（pass / reject / give_up）
   │
   ├─ [Level 1] extract_claims  ← 提取可验证断言
   ├─ [Level 1] fast_verify     ← 轻量级快速验证，淘汰明显弱想法
   │     ├─ [fast_preview 模式] → finalize_idea → END
   │     └─ [proceed] → Level 2
   │
   ├─ [Level 2] verify_claims   ← 多源证据深度搜索
   ├─ [Level 2] verification_decision
   │     ├─ accept → Level 3
   │     ├─ conditional_accept → Level 3
   │     ├─ refine → targeted_refine → extract_claims（循环）
   │     ├─ search → verify_claims（追加搜索预算）
   │     └─ reject → select_painpoint（重新开始）
   │
   ├─ [Level 3] final_audit     ← 最终审计（pass / reject / give_up）
   ├─ finalize_idea             ← 确认最终想法
   │
   └─ [按 output_mode 分支]
         ├─ fast_preview / validated_idea → END
         ├─ proposal → generate_proposal → END
         └─ full → plan_experiment → generate_scaffold → END
                    ∥ generate_proposal → END
```

### 多 Agent 协作机制

系统设计了 5 个专业化 Agent，各司其职：

| Agent | 文件 | 职责 |
|-------|------|------|
| **IdeationAgent** | `agents/ideation_agent.py` | 结合领域痛点、相关论文、跨领域迁移模式，用 DeepSeek 生成创新研究想法 |
| **TrendAgent** | `agents/trend_agent.py` | 监控 arXiv 前沿趋势，发现新兴研究方向，为构思提供趋势上下文 |
| **ReviewerAgent** | `agents/reviewer_agent.py` | 从新颖性、可行性、影响力、技术深度 4 个维度对想法打分（1-5分） |
| **CodeCheckerAgent** | `agents/code_checker_agent.py` | 评估想法在代码层面的可实现性，给出技术风险评估 |
| **PlanningAgent** | `agents/planning_agent.py` | 根据确认的想法，生成完整的实验方案、基线对比方案、评估指标 |
| **BaseAgent** | `agents/base_agent.py` | 所有 Agent 的基类，封装 LLM 调用、Agentic Tool Use、重试逻辑 |

### LangGraph 工作流设计

工作流的核心是**条件边（Conditional Edges）**，决定流程走向：

- `should_refine_or_proceed`：评审评分 ≥ 阈值时继续，否则触发 `refine_idea` 循环
- `should_continue_iteration`：综合评分、迭代次数、新颖性分数决定是再迭代还是确认想法
- `route_experiment_type`：纯理论想法直接结束，需要代码实验的继续走实验流程
- `route_user_completed`：轮询用户是否上传了实验结果

状态对象 `ResearchState` 贯穿整个工作流，记录每个阶段的中间产出，支持序列化为 JSON 做断点续传。

### 知识库架构

```
ChromaDB 向量数据库
   │
   ├── Paper Embeddings（论文摘要的向量表示）
   │     └── 使用 all-MiniLM-L6-v2 模型生成 384 维向量
   │
   └── 检索流程
         ├── 1. 将查询文本向量化
         ├── 2. 余弦相似度搜索 Top-K 论文
         └── 3. 返回最相关文献供 Agent 参考
```

论文来源：
- **Semantic Scholar API**：学术论文检索，支持年份过滤、引用量排序（需 API Key）
- **OpenAlex API**：免费开放学术目录（2.5 亿+论文），无需 API Key，作为默认后端
- **arXiv API**：最新预印本搜索，发现前沿研究，始终免费可用
- **Tavily Search**：网页搜索，能找到最新预印本和技术博客
- **DuckDuckGo**：免费网页搜索降级方案，无需任何配置
- **Papers With Code**：SOTA 排行榜和方法库查询
- **GitHub Search**：开源代码实现搜索
- **综述论文提取**：系统会识别高引用综述论文，用 LLM 提取结构化领域知识

### 技术迁移库

内置 **20+ 种跨领域技术迁移模式**，每种模式包含：
- 来源领域（如 NLP、医学影像、生成模型）
- 技术方法（如 Transformer、U-Net、Diffusion）
- 适用痛点关键词
- 在遥感场景的应用示例
- 核心迁移洞察

IdeationAgent 在生成想法时，会智能匹配当前痛点对应的迁移模式，同时支持 LLM 动态生成新迁移方案。

### 核心评分机制

`ReviewerAgent` 从 4 个维度评分，满分 5 分：

- **新颖性（Novelty）**：与现有工作的差异程度
- **可行性（Feasibility）**：实现难度和资源需求
- **影响力（Impact）**：对领域的潜在贡献
- **技术深度（Technical Depth）**：方法论的深度和创新性

综合评分 ≥ `SCORE_THRESHOLD`（默认 4.0）才会进入实验规划阶段。

---

## 项目结构

```
IdeaSpark/
├── src/ideaspark/              # 核心源码
│   ├── agents/                 # AI Agent 定义
│   │   ├── base_agent.py       # Agent 基类（LLM 调用封装、Agentic Tool Use）
│   │   ├── ideation_agent.py   # 研究想法生成 Agent
│   │   ├── trend_agent.py      # 前沿趋势分析 Agent（v1.1 新增）
│   │   ├── reviewer_agent.py   # 学术评审 Agent
│   │   ├── code_checker_agent.py # 代码可行性检查 Agent
│   │   └── planning_agent.py   # 实验规划 Agent
│   ├── graph/                  # LangGraph 工作流
│   │   ├── workflow.py         # 工作流图定义与编译（含 output-only 子图）
│   │   ├── nodes.py            # 所有工作流节点实现（四级漏斗：funnel_recall/screen/fast_verify/final_audit）
│   │   ├── edges.py            # 条件边逻辑（route_screening/fast_verify/final_audit/after_finalize）
│   │   └── state.py            # ResearchState 状态定义
│   ├── knowledge/              # 知识库模块
│   │   ├── vectorstore.py      # ChromaDB 向量存储
│   │   ├── crawler.py          # 论文爬取与索引
│   │   ├── survey_extractor.py # 综述论文知识提取
│   │   ├── knowledge_updater.py # 知识库增量更新
│   │   └── painpoint_dict.py   # 遥感痛点字典
│   ├── tools/                  # 外部工具集成
│   │   ├── tool_registry.py    # 工具注册中心（Agentic Search 核心）
│   │   ├── search_toolkit.py   # 统一搜索门面（11 种工具注册）
│   │   ├── semantic_scholar.py # Semantic Scholar API 客户端
│   │   ├── openalex.py         # OpenAlex API 客户端（免费降级）
│   │   ├── arxiv_search.py     # arXiv 预印本搜索
│   │   ├── tavily_search.py    # Tavily 搜索客户端
│   │   ├── duckduckgo_search.py # DuckDuckGo 免费搜索
│   │   ├── github_search.py    # GitHub 代码仓库搜索
│   │   ├── paperswithcode.py   # Papers With Code SOTA 查询
│   │   ├── content_extractor.py # 网页正文提取（trafilatura）
│   │   ├── novelty_checker.py  # 新颖性检查（向量相似度）
│   │   ├── tech_transfer.py    # 技术迁移模式库（20+ 种）
│   │   └── result_parser.py    # 实验结果解析
│   ├── llm/                    # LLM 客户端
│   │   ├── base.py             # LLM 基类与消息类型定义
│   │   ├── deepseek.py         # DeepSeek API 客户端
│   │   └── router.py           # LLM 路由（按任务类型选择模型）
│   ├── gui/                    # NiceGUI 图形界面
│   │   ├── app.py              # GUI 主入口（路由配置）
│   │   ├── state.py            # GUI 应用状态管理
│   │   ├── design_system.py    # 设计系统（颜色、字体）
│   │   └── pages/              # 各页面实现
│   │       ├── home.py         # 首页（研究方向输入）
│   │       ├── progress.py     # 进度页（实时进度展示）
│   │       ├── results.py      # 结果页（产出文件浏览）
│   │       └── settings.py     # 设置页（API Key 配置）
│   ├── pipeline/               # 流水线编排
│   │   └── orchestrator.py     # 主编排器（启动/恢复工作流，degraded finalize）
│   ├── retrieval/              # 结构化检索模块（v1.1 新增）
│   │   ├── academic.py         # 学术论文检索器
│   │   ├── web.py              # 网页内容检索器
│   │   ├── code.py             # 代码仓库检索器
│   │   └── memory.py           # 研究记忆检索器
│   ├── verification/           # 研究验证模块（v1.2 新增，v1.3 升级为四级漏斗）
│   │   ├── claim_extractor.py  # 断言提取器
│   │   ├── verification_agent.py # 验证 Agent（多源证据搜索，含 grounded 标记）
│   │   ├── evidence_aligner.py # 证据对齐器
│   │   ├── confidence_estimator.py # 多维置信度评估
│   │   ├── verification_planner.py # 验证决策规划器（含 conditional_accept 路径）
│   │   └── targeted_refiner.py # 定向改进生成器
│   ├── config/                 # 配置管理
│   │   ├── settings.py         # 环境变量加载与默认值
│   │   └── disciplines.py      # 学科领域配置
│   ├── output/                 # 输出生成
│   │   └── code_scaffold.py    # PyTorch 代码脚手架生成
│   └── models.py               # 数据模型（Paper、Idea、Review 等）
│
├── data/                       # 数据目录
│   ├── vectordb/               # ChromaDB 向量数据库（自动生成）
│   ├── papers/                 # 论文元数据缓存（自动生成）
│   ├── checkpoints/            # 工作流断点文件
│   ├── catalogs/               # 基线方法和数据集目录
│   │   ├── baselines.json      # 内置基线方法列表
│   │   └── datasets.json       # 内置数据集列表
│   └── painpoint_dict.json     # 遥感研究痛点字典
│
├── experiments/                # 实验产出（自动生成）
│   └── <timestamp>_<idea_id>/  # 每次运行的独立输出目录
│       ├── proposal.md         # 研究提案
│       ├── experiment_plan.md  # 实验方案
│       ├── model_scaffold.py   # 代码脚手架
│       └── results_template.json # 实验结果模板
│
├── scripts/
│   ├── build.ps1               # Windows 打包脚本（PyInstaller）
│   └── build.sh                # Linux/macOS 打包脚本
│
├── run_gui.py                  # GUI 启动入口
├── pyproject.toml              # 项目配置与依赖声明
├── requirements.txt            # pip 依赖列表
├── .env.example                # 环境变量配置模板
└── ideaspark.spec              # PyInstaller 打包配置
```

---

## 配置说明

### 关键参数详解

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_ITERATIONS` | `10` | 构思迭代上限，越大越容易找到高分想法，但耗时更长 |
| `SCORE_THRESHOLD` | `4.0` | 想法通过的最低评分（1-5分），建议 3.5-4.5 |
| `DEEPSEEK_MODEL` | `deepseek-v4-pro` | 使用的模型，`deepseek-v4-pro` 推理最强，`deepseek-v4-flash` 更快更便宜 |
| `PAPER_SEARCH_PROVIDER` | `auto` | 论文搜索来源，`auto` 模式会自动选最优 |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | 向量嵌入模型，首次运行会自动下载（约 80MB） |
| `RESEARCH_DOMAIN` | `遥感图像解译` | 研究领域描述，影响论文检索和想法生成的方向（可自定义） |

### 调整评分阈值

如果系统经常无法生成满意的想法（迭代次数用完），可以适当降低评分阈值：

```bash
# 降低到 3.5，更容易通过
ideaspark run --score-threshold 3.5

# 或在 .env 中永久修改
SCORE_THRESHOLD=3.5
```

### 控制 API 成本

每次完整工作流调用 LLM 约 10-30 次（取决于迭代次数）。降低成本的方法：

```bash
# 减少最大迭代次数
ideaspark run --max-iterations 3

# 在 .env 中改用更便宜更快的模型（推理能力稍弱）
DEEPSEEK_MODEL=deepseek-v4-flash
```

---

## 内置资源

### 遥感研究痛点（12 个）

系统内置了遥感深度学习领域的多个核心研究痛点，包括：
边界精度不足、小目标漏检、多尺度特征融合、跨域泛化、多模态数据融合、标注成本、实时处理效率、变化检测、不规则形状处理等。

查看完整列表：
```bash
ideaspark list-painpoints
```

### 技术迁移模式（20+）

| 来源领域 | 代表技术 |
|----------|----------|
| 自然语言处理 | Transformer、Prompt Learning、Masked Pre-training |
| 医学影像分析 | U-Net、Attention U-Net、Boundary-aware Loss |
| 生成模型 | Diffusion Models、GAN Refinement、VAE |
| 视频理解 | Temporal Attention、Optical Flow |
| 图神经网络 | GNN、Graph Attention Networks |
| 基础模型 | SAM、CLIP、Mamba/SSM |
| 对比学习 | Temporal Contrastive Learning |
| 知识蒸馏 | Knowledge Distillation for Edge Deployment |
| 主动学习 | Active Learning for Annotation |

### 内置数据集

| 数据集 | 分辨率 | 来源 |
|--------|--------|------|
| WHU Building Dataset | 0.3m | 航空 |
| Massachusetts Buildings | 1.0m | 航空 |
| Inria Aerial Image Labeling | 0.3m | 航空 |
| SpaceNet Buildings V2 | 0.3-0.5m | 卫星 |
| LoveDA | 0.3m | 卫星/航空 |
| AIRS | 0.075m | 航空 |

---

## 注意事项与常见问题

### 首次运行必须初始化知识库

```bash
ideaspark init --limit 50
```

不执行这一步，系统没有论文可以检索，想法生成质量会大幅下降。

### 嵌入模型首次下载较慢

`all-MiniLM-L6-v2` 模型约 80MB，首次运行时会从 HuggingFace 自动下载。国内网络可能较慢，可以提前手动下载或配置镜像：

```bash
# 设置 HuggingFace 国内镜像
HF_ENDPOINT=https://hf-mirror.com
```

### API 限速问题（429 错误）

- **Semantic Scholar 公共 API**：约 100 请求/5分钟，遇到限速等待几分钟重试，或申请 API Key
- **Tavily**：免费套餐每月 1000 次，够用
- **DeepSeek**：按量付费，注意控制迭代次数

### 断点续传

工作流意外中断后，可以恢复继续运行：

```bash
# 查看断点文件
ls data/checkpoints/

# 从断点恢复
ideaspark resume data/checkpoints/wait_<timestamp>.json
```

### 提高想法质量

- 适当增加 `MAX_ITERATIONS`（推荐 5-10）
- 使用 `deepseek-v4-pro` 模型（默认，推理能力最强）
- 配置 Tavily API Key，让系统检索到更多最新论文
- 定期运行 `ideaspark update-knowledge` 更新知识库

### Windows 路径问题

在 Windows 上运行时，如遇到路径相关报错，确保：
1. 不要在含中文或空格的目录下运行
2. 使用管理员权限（如有权限问题）

### 常见错误处理

| 错误信息 | 原因 | 解决方法 |
|----------|------|----------|
| `DEEPSEEK_API_KEY not set` | .env 未配置 | 复制 .env.example 并填写 Key |
| `ChromaDB collection error` | 向量库损坏 | 删除 `data/vectordb/` 目录，重新 init |
| `Recursion limit exceeded` | 迭代太多节点 | 减少 `MAX_ITERATIONS` 或联系开发者 |
| `No papers found` | 网络问题 | 检查网络连接，或重新执行 init |

---

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| LLM 引擎 | DeepSeek-V4（deepseek-v4-pro） |
| 工作流编排 | LangGraph |
| 向量数据库 | ChromaDB |
| 嵌入模型 | all-MiniLM-L6-v2（Sentence Transformers） |
| 论文搜索 | Tavily API + Semantic Scholar API |
| GUI 框架 | NiceGUI |
| 打包工具 | PyInstaller |

---

## 路线图

| 功能 | 状态 | 说明 |
|------|------|------|
| 多 Agent 构思工作流 | ✅ 已完成 | |
| 实验方案生成 | ✅ 已完成 | |
| 代码脚手架生成 | ✅ 已完成 | |
| NiceGUI 图形界面 | ✅ 已完成 | |
| 综述论文知识提取 | ✅ 已完成 | |
| Agentic Search（多源智能检索） | ✅ v1.1 完成 | 11 种工具，自动降级 |
| 前沿趋势分析 Agent | ✅ v1.1 完成 | arXiv 趋势监控 |
| 自增长研究记忆 | ✅ v1.1 完成 | 避免重复探索 |
| 混合检索（语义 + 关键词） | ✅ v1.1 完成 | 提升召回率 |
| 研究验证系统（Verification Runtime） | ✅ v1.2 完成 | 基于证据的多轮验证 |
| 四级漏斗验证架构 | ✅ v1.3 完成 | Level 0-3 递进筛选，早期淘汰低质想法 |
| 输出模式控制（Output Mode） | ✅ v1.3 完成 | fast_preview / validated_idea / proposal / full |
| Output-Only 流 | ✅ v1.3 完成 | 已验证想法直接生成产出，跳过重复验证 |
| 优雅降级（Degraded Finalize） | ✅ v1.3 完成 | checkpoint 恢复，保证有产出地失败 |
| 自动论文写作 | 🚧 规划中 | IEEE TGRS 格式 LaTeX 生成 |
| 双语论文输出 | 🚧 规划中 | 英文 + 中文版本 |
| 智能图表生成 | 🚧 规划中 | 自动生成论文图表 |

---

## 更新日志

### v1.3（2026-06）

**重大架构升级：四级漏斗验证流水线 + 输出模式控制 + 优雅降级**

#### 核心变更

- **统一验证路径，移除 Feature Flag**
  - 删除 `VERIFICATION_ENABLED` 配置项，验证系统成为唯一评估路径，彻底移除旧版 LLM 打分分支
  - 工作流不再需要双路切换，代码更简洁，行为更可预测

- **四级漏斗验证架构（Multi-Level Verification Funnel）**
  - 原有的平坦验证流程升级为 4 个递进筛选层级：
    - **Level 0 — `funnel_recall` + `screen_idea`**：快速召回相关知识，对想法做初步筛选（pass / reject / give_up）
    - **Level 1 — `fast_verify`**：轻量级快速验证，在耗资源的深度搜索前淘汰明显弱想法
    - **Level 2 — `verify_claims`**：多源证据搜索的完整深度验证（保持 v1.2 行为）
    - **Level 3 — `final_audit`**：深度验证通过后的最终审计，确认 accept / reject / give_up
  - 新增条件边：`route_screening`、`route_fast_verify`、`route_final_audit`
  - **效果**：低质量想法在 Level 0/1 被早期拦截，节省搜索预算；高质量想法才进入耗时的深度验证

- **输出模式（Output Mode）**
  - 新增 `output_mode` 参数，控制运行深度，按需取舍速度与产出丰富度：

    | 模式 | 说明 |
    |------|------|
    | `fast_preview` | 仅完成 Level 1 快速验证后立即结束，适合快速探索 |
    | `validated_idea`（默认） | 完整验证流程，输出验证通过的研究想法 |
    | `proposal` | 在 `validated_idea` 基础上追加生成研究提案（proposal.md）|
    | `full` | 完整流程：验证 + 提案 + 实验方案 + 代码脚手架 |

- **Output-Only 流（`stream_output_only()`）**
  - 新增 `ResearchWorkflow.stream_output_only()` 方法
  - 支持在已验证想法的基础上单独生成后续产出（提案 / 实验方案 / 代码脚手架），无需重跑构思和验证阶段
  - 输入 `seed_state`（含 `final_idea` 等字段），从 `finalize_idea` 节点重入工作流

- **优雅降级（Degraded Finalize）**
  - 新增 `_degraded_finalize()` 机制：当工作流因 `GraphRecursionError` 或其他异常中断时，自动从 LangGraph checkpoint 恢复 best-so-far 状态
  - 若存在 `current_idea` 但尚未 `final_idea`，强制以 `conditional_accept` 动作收尾，保证有产出地失败
  - 不再让迭代次数过多导致硬崩溃

- **LangGraph Checkpointing 修复**
  - 每次运行生成稳定的 `thread_id`（UUID），所有 checkpoint 写入和读取使用同一 ID
  - 修正 `_degraded_finalize` 中之前使用硬编码 `"default"` 导致无法恢复的 bug
  - 递归限制公式修正为按实际节点步数计算：`max_iterations × (8 + verification_max_rounds × 5) + 20`，去除了错误的 80 硬顶

#### 数据模型扩展

- `VerificationAction` 新增 `CONDITIONAL_ACCEPT`：证据不充分但无明确矛盾时的条件接受路径
- `EvidenceItem` 新增 `grounded: bool` 字段：标记证据是否经过真实工具调用的文档核对（未核对证据在置信度计算中降权）
- `Paper` 新增 `full_text_sections: dict[str, str]`：存储 PDF 解析的分章节全文，`to_document_text()` 自动纳入方法/实验/结论章节，提升向量检索质量
- `IdeaProposal` 新增 `technical_approach: str`：构思 LLM 输出的 200-300 字详细技术方案描述
- `ExperimentConfig.review` 和 `code_feasibility` 改为 `Optional`，兼容跳过代码可行性检查的流程

#### GUI 进度追踪增强

- `ProgressInfo` 新增：
  - `output_mode`：当前运行深度
  - `attempt_history`：外层构思循环的历程记录，每条含想法标题、当前阶段、裁决结果、拒绝原因
  - `overturn_events`：自我推翻事件列表，记录每个被否定断言的详细信息（置信度变化、矛盾来源）
  - `current_verification_claims`：当前轮次断言及裁决
  - `verification_round`、`verification_budget_remaining` 等验证进度字段
- `GUIWorkflowRunner.run()` / `stream()` 新增 `retrieve_top_k` 和 `output_mode` 参数
- 新增 `ApplicationService` 预热机制：在后台线程提前加载服务，减少首次启动延迟

#### 移除内容

- 删除 `verification_enabled` Feature Flag 及旧版 LLM 打分节点：`check_novelty`、`review_idea`、`check_code_feasibility`、`decide_next_action`、`refine_idea`
- 删除实验执行节点（暂不支持）：`wait_for_user`、`run_experiment`、`validate_results`、`parse_results`
- 删除条件边：`should_continue_iteration`、`should_refine_or_proceed`、`should_use_verification`、`route_user_completed`、`route_experiment_type`
- 删除文件：`knowledge/retrieval_evaluator.py`、`knowledge/web_search.py`、`pipeline/checkpoint_manager.py`

#### 配置变更

- `.env` 移除配置项：`VERIFICATION_ENABLED`（验证系统现为唯一路径，无需开关）
- `.env` 新增建议项：`OUTPUT_MODE`（对应 `fast_preview` / `validated_idea` / `proposal` / `full`，默认 `validated_idea`）

---

### v1.2（2026-06）

**重大升级：Research Verification Runtime — 基于证据的研究想法验证系统**

#### 新增功能

- **Research Verification Runtime（研究验证流水线）**
  - 全新 `verification/` 模块，包含 6 个核心组件：
    - `ClaimExtractor`：从研究想法中自动提取可验证断言（方法、新颖性、数据集、基准、架构、可行性）
    - `VerificationAgent`：对每条断言进行多源证据搜索和事实核查
    - `EvidenceAligner`：对齐证据与断言，判断支持/矛盾/中立/先行工作关系
    - `ConfidenceEstimator`：多维置信度评估（新颖性、可行性、证据密度、矛盾率、实现支持、实验可靠性）
    - `VerificationPlanner`：智能决策器，决定 Accept / Targeted Refinement / Continue Search / Reject
    - `TargetedRefiner`：根据验证失败的具体断言生成定向改进建议
  - **替代传统 LLM 评分**：新系统通过实际搜索证据来验证想法，而非依赖 LLM 主观打分
  - **多轮迭代验证**：支持最多 5 轮验证循环，每轮自动调整搜索策略
  - **搜索预算管理**：可配置验证阶段总搜索预算（默认 30 次），避免过度消耗 API 额度
  - **Feature Flag 支持**：通过 `VERIFICATION_ENABLED=true/false` 灵活切换新旧系统

- **工作流架构升级**
  - 新增 3 个工作流节点：`extract_claims` → `verify_claims` → `verification_decision`
  - 新增条件边：`route_verification_decision`（accept/refine/search/reject 四路分支）
  - 新增 `targeted_refine` 节点：针对验证失败的断言做定向改进，而非全量重新生成
  - 新旧系统可通过配置灵活切换，旧系统作为 legacy fallback 保留

- **数据模型扩展**
  - 新增枚举：`ClaimType`、`VerificationStatus`、`RelationType`、`VerificationAction`
  - 新增数据类：`Claim`、`EvidenceItem`、`ClaimVerdict`、`VerificationResult`
  - `VerificationResult` 提供加权综合置信度 `overall_confidence`（多维度加权）

#### 改进优化

- **Agent 工具调用轮次提升**：`agent_max_tool_rounds` 默认值从 3 提升至 6，允许更深入的搜索探索
- **LangGraph 递归限制优化**：根据验证系统动态计算递归限制，避免复杂验证流程超限
- **Prompt 模板化**：新增 `config/prompts/` 目录，验证相关 prompt 使用 YAML 模板管理
- **状态序列化增强**：所有验证数据模型支持 `to_dict()` / `from_dict()` 双向序列化，兼容断点续传

#### 配置变更

- `.env` 新增配置项：
  - `VERIFICATION_ENABLED`：启用验证系统（默认 `true`，设为 `false` 退回旧 LLM 打分）
  - `VERIFICATION_MAX_ROUNDS`：最大验证轮次（默认 5）
  - `VERIFICATION_NOVELTY_THRESHOLD`：新颖性置信度通过阈值（默认 0.75）
  - `VERIFICATION_FEASIBILITY_THRESHOLD`：可行性置信度通过阈值（默认 0.8）
  - `VERIFICATION_CONTRADICTION_MAX`：矛盾率最大容忍值（默认 0.3）
  - `VERIFICATION_EVIDENCE_MIN`：最低证据密度要求（默认 0.5）
  - `VERIFICATION_SEARCH_BUDGET`：验证阶段搜索预算（默认 30）
  - `VERIFICATION_IMPROVEMENT_EPSILON`：改进停滞检测阈值（默认 0.02）

---

### v1.1（2025-06）

**重大升级：Agentic Search + 多源检索 + 研究记忆**

#### 新增功能

- **Agentic Search 架构**
  - 全新 `ToolRegistry` + `SearchToolkit` 系统，Agent 可自主决策调用哪些搜索工具
  - 11 种搜索工具统一注册：`search_papers`、`search_web`、`search_code`、`search_sota`、`search_local_kb`、`find_similar_papers`、`search_methods`、`search_arxiv`、`search_web_free`、`extract_content`、`search_memory`
  - 智能降级策略：每种搜索都有免费 fallback，零配置即可运行

- **多源论文检索**
  - 新增 **OpenAlex** 客户端（2.5 亿+论文，免费无需 Key，作为 Semantic Scholar 默认降级）
  - 新增 **arXiv** 搜索（最新预印本，支持类别过滤）
  - 新增 **DuckDuckGo** 搜索（Tavily 的免费降级方案）
  - 新增 **GitHub** 代码仓库搜索（评估开源实现）
  - 新增 **Papers With Code** 集成（SOTA 排行榜 + 方法库查询）
  - 新增 **trafilatura** 网页正文提取（从 URL 提取干净文本）

- **TrendAgent（前沿趋势分析 Agent）**
  - 自动监控 arXiv 最新预印本，识别新兴研究方向
  - 为 IdeationAgent 提供趋势上下文，生成更前沿的研究想法

- **自增长研究记忆**
  - 新增 `MemoryType` 模型：paper / idea / review / experiment_plan / failure_case / code_insight
  - VectorStore 支持研究记忆的存储和语义检索
  - Agent 自动积累历史研究经验，避免重复探索失败方向

- **结构化检索模块（`retrieval/`）**
  - 拆分为 academic、web、code、memory 四大检索器
  - 统一接口，方便扩展新的检索后端

#### 改进优化

- **混合检索**：VectorStore 新增 `hybrid_search()` 方法，结合语义相似度和关键词匹配，提升召回率
- **GUI 大幅改进**：进度页实时展示、结果页文件浏览和下载、设置页更友好的 API Key 配置
- **更丰富的内置目录**：baselines.json 扩展至 40+ 基线方法，datasets.json 扩展至 30+ 数据集
- **LLM 客户端增强**：DeepSeek 客户端改进重试机制、流式输出、错误处理
- **BaseAgent 升级**：支持 Agentic Tool Use，Agent 可在推理过程中自主调用工具
- **打包优化**：PyInstaller 打包脚本全面改进，支持内置离线 embedding 模型
- **技术迁移库扩展**：tech_transfer.py 新增更多迁移模式

#### 配置变更

- `.env.example` 新增配置项：
  - `OPENALEX_EMAIL`：配置后启用 OpenAlex polite pool（10 req/s）
  - `DUCKDUCKGO_ENABLED`：是否启用 DuckDuckGo 降级（默认 true）
  - `GITHUB_TOKEN`：GitHub 搜索 token（可选，不配置有速率限制）
  - `ARXIV_CATEGORIES`：arXiv 搜索类别过滤

#### 依赖新增

- `arxiv>=2.1`
- `duckduckgo-search>=7.0`
- `trafilatura>=1.8`

---

## License

MIT License — 随便用，记得保留版权声明就好。
