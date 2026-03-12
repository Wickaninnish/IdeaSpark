# FARS 迭代式多Agent协作系统扩展方案

## 概述

**保留现有迭代式多Agent协作架构**，扩展知识检索、实验规划和论文写作能力。

**核心原则**：
- 保留LangGraph工作流和迭代循环机制
- 在现有流程基础上扩展新节点
- 支持工作流暂停/恢复（人机交互）
- 输出：IEEE TGRS格式LaTeX论文

**扩展后流程**：
```
┌─────────────────── 迭代循环（保留） ───────────────────┐
│ 选择痛点 → 检索论文(+PDF) → 生成想法 → 新颖性 → 评审 → 可行性 → 决策 │
└──────────────────────────────────────────────────────┘
                              ↓ 通过
                    确定最终想法(finalize_idea)
                              ↓
                    规划实验(plan_experiment) ←── Planning Agent
                              ↓
                    生成实验脚手架(scaffold)
                              ↓
                    [暂停等待用户实验]  ←── 人机交互点
                              ↓
                    解析结果(parse_results) ←── Result Parser
                              ↓
               ┌──→ 分节写作(generate_sections) ←── Writing Agent
               │              ↓
               │      整合论文(integrate_paper)
               │              ↓
               └── 润色(polish) ──→ [迭代修改或完成]
                              ↓
                       输出LaTeX论文
```

---

## 一、ResearchState 扩展

**文件**: `src/fars/graph/state.py` (修改)

新增字段：
```python
# === 知识检索增强 ===
pdf_sources: list[str]                    # 用户提供的PDF路径
parsed_pdf_content: list[dict]            # PyMuPDF解析结果
enhanced_papers: list[dict]               # Tavily+PDF合并结果

# === 实验规划阶段 ===
experiment_plan: Optional[dict]           # 实验方案
experiment_type: str                      # "code_required" | "theoretical"
experiment_scaffold: Optional[dict]       # 代码脚手架
remote_sensing_constraints: dict          # 遥感领域约束

# === 人机交互阶段 ===
waiting_for_user: bool                    # 是否等待用户
user_experiment_completed: bool           # 用户是否完成
user_results_path: str                    # 结果JSON路径
user_visualization_desc: str              # 可视化描述

# === 结果解析阶段 ===
parsed_results: Optional[dict]            # 解析后的结果
visualization_elements: list[dict]        # 可视化元素

# === 论文写作阶段 ===
paper_sections: dict[str, str]            # 各节内容
paper_draft: str                          # LaTeX草稿
paper_final: str                          # 最终论文
writing_iteration: int                    # 写作迭代次数
```

---

## 二、数据模型扩展

**文件**: `src/fars/models.py` (修改)

```python
@dataclass
class ExperimentPlan:
    """实验方案"""
    plan_id: str
    idea_id: str
    objective: str
    datasets: list[dict]                  # [{name, resolution, reason}]
    proposed_method: str
    baselines: list[str]
    metrics: list[dict]                   # [{name, formula, why}]
    implementation_steps: list[str]
    expected_results: str
    timestamp: datetime

@dataclass
class ExperimentResult:
    """实验结果"""
    result_id: str
    plan_id: str
    metrics: dict[str, dict]              # {method: {metric: value}}
    best_epoch: int
    is_successful: bool
    visualization_descriptions: dict[str, str]
    failure_analysis: Optional[str]

@dataclass
class PaperDraft:
    """论文草稿"""
    draft_id: str
    title: str
    abstract: str
    sections: dict[str, str]              # {section_name: latex_content}
    references_bibtex: str
    full_latex: str
```

---

## 三、扩展工作流节点

**文件**: `src/fars/graph/workflow.py` (修改)

### 保留现有节点
- `select_painpoint`, `retrieve_papers`, `generate_idea`
- `check_novelty`, `review_idea`, `check_code_feasibility`
- `decide_next_action` (迭代决策)

### 新增节点（7个）

| 节点 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `finalize_idea` | 确认最终想法 | current_idea, review | final_idea |
| `plan_experiment` | 生成实验方案 | final_idea | experiment_plan |
| `generate_scaffold` | 生成代码脚手架 | experiment_plan | experiment_scaffold |
| `wait_for_user` | 暂停等待用户 | - | waiting_for_user |
| `parse_results` | 解析实验结果 | user_results_path | parsed_results |
| `generate_sections` | 分节写作 | all_context | paper_sections |
| `polish_paper` | 润色论文 | paper_sections | paper_final |

### 新增条件边（3个）

```python
# 1. 实验类型判断
workflow.add_conditional_edges(
    "plan_experiment",
    lambda s: "code" if s["experiment_type"] == "code_required" else "theory",
    {"code": "generate_scaffold", "theory": "parse_results"}
)

# 2. 用户完成判断
workflow.add_conditional_edges(
    "wait_for_user",
    lambda s: "done" if s["user_experiment_completed"] else "wait",
    {"done": "parse_results", "wait": "wait_for_user"}
)

# 3. 写作迭代判断
workflow.add_conditional_edges(
    "polish_paper",
    lambda s: "done" if s["writing_iteration"] >= 2 else "revise",
    {"done": END, "revise": "generate_sections"}
)
```

---

## 四、新增Agent实现

### 4.1 PDF解析模块
**新文件**: `src/fars/knowledge/pdf_parser.py`

```python
class PDFParser:
    def extract_sections(self, pdf_path: Path) -> dict[str, str]:
        """使用PyMuPDF提取Abstract和Conclusion"""
        
    def download_arxiv_pdf(self, url: str, save_dir: Path) -> Path:
        """下载arXiv PDF"""
```

### 4.2 Planning Agent
**新文件**: `src/fars/agents/planning_agent.py`

```python
class PlanningAgent(BaseAgent):
    def __init__(self, temperature=0.5):
        super().__init__(name="PlanningAgent", prompt_file="planning.yaml", ...)
    
    def run(self, input_data: dict) -> dict:
        """生成实验方案：数据集选择、方法设计、评价指标"""
```

**新文件**: `src/fars/config/prompts/planning.yaml`
- 系统角色：遥感实验设计专家
- 输出：experiment_protocol.md格式

### 4.3 Result Parser
**新文件**: `src/fars/tools/result_parser.py`

```python
class ResultParser:
    def parse_json(self, json_path: Path) -> ExperimentResult:
        """解析用户上传的实验结果JSON"""
        
    def validate_format(self, data: dict) -> bool:
        """验证JSON格式"""
```

### 4.4 Writing Agent
**新文件**: `src/fars/agents/writing_agent.py`

```python
class WritingAgent(BaseAgent):
    def __init__(self, temperature=0.7):
        super().__init__(name="WritingAgent", prompt_file="writing.yaml", ...)
    
    def generate_section(self, section_name: str, context: dict) -> str:
        """生成单个章节的LaTeX内容"""
        
    def integrate_paper(self, sections: dict) -> str:
        """整合所有章节为完整论文"""
        
    def handle_negative_results(self, result: ExperimentResult) -> str:
        """分析失败原因：遥感成像原理/模型归纳偏置"""
```

**新文件**: `src/fars/config/prompts/writing.yaml`
- 系统角色：IEEE TGRS论文写作专家
- 分节Prompt：Abstract, Introduction, Method, Experiments, Conclusion
- 负面结果处理指令

---

## 五、人机交互实现

### 5.1 工作流暂停机制

使用LangGraph的`interrupt`功能：

```python
# graph/nodes.py
def wait_for_user(state: ResearchState) -> dict:
    if not state.get("user_experiment_completed"):
        # 触发中断，保存检查点
        raise NodeInterrupt("等待用户完成实验")
    return state
```

### 5.2 CLI交互命令

**修改**: `src/fars/__main__.py`

```bash
# 运行完整工作流（会在wait_for_user暂停）
fars run --max-iterations 5

# 上传实验结果并恢复
fars upload-results ./results.json --desc "图1展示了..."
fars resume

# 查看当前状态
fars status
```

### 5.3 检查点管理

**新文件**: `src/fars/pipeline/checkpoint_manager.py`

```python
class CheckpointManager:
    def save(self, state: ResearchState, checkpoint_id: str):
        """保存状态到文件"""
        
    def load(self, checkpoint_id: str) -> ResearchState:
        """加载状态"""
        
    def list_checkpoints(self) -> list[str]:
        """列出所有检查点"""
```

---

## 六、文件清单

### 新建文件（10个）
| 文件 | 功能 | 行数 |
|------|------|------|
| `src/fars/knowledge/pdf_parser.py` | PDF解析 | ~200 |
| `src/fars/agents/planning_agent.py` | 实验规划 | ~250 |
| `src/fars/agents/writing_agent.py` | 论文写作 | ~400 |
| `src/fars/tools/result_parser.py` | 结果解析 | ~150 |
| `src/fars/pipeline/checkpoint_manager.py` | 检查点管理 | ~100 |
| `src/fars/config/prompts/planning.yaml` | Planning Prompt | ~80 |
| `src/fars/config/prompts/writing.yaml` | Writing Prompt | ~150 |
| `src/fars/output/templates/ieee_tgrs.tex` | LaTeX模板 | ~100 |
| `data/catalogs/datasets.json` | 遥感数据集目录 | ~200 |
| `data/catalogs/baselines.json` | Baseline方法目录 | ~100 |

### 修改文件（6个）
| 文件 | 修改内容 |
|------|---------|
| `src/fars/graph/state.py` | 添加15+个新字段 |
| `src/fars/graph/workflow.py` | 添加7个节点、3个条件边 |
| `src/fars/graph/nodes.py` | 实现新节点函数 |
| `src/fars/models.py` | 添加ExperimentPlan, ExperimentResult, PaperDraft |
| `src/fars/agents/ideation_agent.py` | 添加遥感约束验证 |
| `src/fars/__main__.py` | 添加upload-results, resume, status命令 |

---

## 七、依赖新增

```toml
# pyproject.toml
[tool.poetry.dependencies]
pymupdf = "^1.24.0"  # PDF解析
```

---

## 八、验证计划

1. **迭代循环测试**（保留功能）：
   ```bash
   fars run --max-iterations 3
   # 验证：构思→评审→决策循环正常
   ```

2. **暂停/恢复测试**：
   ```bash
   fars run  # 在wait_for_user暂停
   fars status  # 查看状态
   fars upload-results ./mock_results.json
   fars resume  # 继续执行
   ```

3. **端到端测试**：
   ```bash
   # 完整流程：构思→规划→[用户实验]→写作
   fars init --limit 20
   fars run --max-iterations 5
   # 手动创建results.json
   fars upload-results ./results.json --desc "..."
   fars resume
   # 验证输出：experiments/*/paper.tex
   ```

---

## 九、关键设计决策

1. **保留LangGraph迭代**：现有构思循环逻辑不变
2. **扩展而非替换**：新节点追加到现有流程末尾
3. **工作流暂停**：使用LangGraph interrupt + 检查点持久化
4. **遥感约束**：在Ideation Prompt中注入领域知识
5. **负面结果处理**：Writing Agent内置分析逻辑
6. **LaTeX输出**：IEEE TGRS格式，便于直接投稿
