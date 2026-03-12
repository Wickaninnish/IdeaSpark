```markdown
# 实验方案：Topology-Aware Graph Bootstrapping for Building Extraction

## 1. 实验目标
本实验旨在验证以下核心假设：通过将遥感图像中的建筑物初始候选建模为图结构，并利用图神经网络（GNN）学习其空间拓扑先验，能够显著降低模型对密集像素级标注的依赖，在仅使用少量标注数据（如10%）的情况下，达到接近全监督模型的建筑物提取精度，并提升提取结果的拓扑规则性。

## 2. 数据集选择

### 2.1 主数据集
- **名称**：Inria Aerial Image Labeling Dataset
- **分辨率**：0.3m
- **下载地址**：https://project.inria.fr/aerialimagelabeling/
- **数据规模**：训练集（180张 5000x5000图像，覆盖5个城市），验证集（20张，固定划分），测试集（官方在线评估）。本实验将使用官方训练集，并按城市划分90%训练，10%验证。
- **选择理由**：
    1. **高分辨率**：0.3m分辨率能清晰展现建筑物细节和边界。
    2. **地理多样性**：覆盖5个不同城市的城区、郊区，便于测试模型泛化能力。
    3. **标准基准**：在建筑物提取研究中被广泛使用，便于与大量现有工作对比。
    4. **标注质量**：像素级二值标注，质量高。

### 2.2 数据预处理
- **图像切割**：将原始5000x5000图像切割为512x512的图块，使用滑动窗口法，重叠率为256像素（50%）。重叠部分在测试时通过平均融合策略处理。
- **归一化**：使用ImageNet数据集（RGB）的均值和标准差进行归一化：`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`。
- **数据增强**（仅应用于训练集图块）：
  - **RandomHorizontalFlip**：概率 `p=0.5`。
  - **RandomVerticalFlip**：概率 `p=0.5`。
  - **RandomRotation**：随机旋转90度的倍数（0， 90， 180， 270）。
  - **ColorJitter**：轻微的颜色抖动以模拟光照变化，参数 `brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05`。
  - **注意**：对标注掩码进行相同的几何变换。

## 3. Baseline 方法

| 方法 | 论文来源 | 选择理由 |
|------|----------|----------|
| **U-Net (Full)** | MICCAI 2015 | 语义分割领域的经典全监督基线，用于确立全监督性能上限。 |
| **DeepLabV3+ (Full)** | ECCV 2018 | 具有强大骨干网络和ASPP模块的先进全监督基线。 |
| **U-Net (10% Data)** | - | 仅使用10%标注数据（随机抽样）训练的U-Net，作为弱监督/半监督的直接性能对比基线。 |
| **CPS (Cross Pseudo Supervision)** | CVPR 2021 | 先进的半监督语义分割方法，使用一致性正则化。我们将实现其10%标注数据版本作为强基线。 |
| **Ours w/o Graph** | - | 我们的方法中移除图神经网络分支，仅使用候选生成和CNN解码器，用于验证GNN拓扑学习的贡献。 |

## 4. 评价指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **IoU (mIoU)** | $\frac{TP}{TP+FP+FN}$ | 主要评价指标。计算所有测试图像的平均IoU。 |
| **F1-Score** | $\frac{2 \times P \times R}{P + R}$ | 精确率(P)与召回率(R)的调和平均，衡量整体准确度。 |
| **Boundary IoU** | 基于预测和真值边界区域（如3像素宽）的IoU | 专门衡量边界分割质量，对建筑物提取至关重要。 |
| **感知域有序度 (FPO)** | 自定义指标（详见注意事项） | 量化提取出的建筑群的排列整齐度（拓扑规则性）。 |

## 5. 训练配置

| 配置项 | 值 | 说明 |
|--------|-----|------|
| 优化器 | AdamW | 默认设置，对Transformer/GNN友好，带权重衰减。 |
| 初始学习率 | 1e-4 (CNN), 1e-3 (GNN) | CNN部分使用较低学习率，GNN部分使用较高学习率，以适应不同模块。 |
| 学习率调度 | CosineAnnealingLR | 余弦退火，`T_max=epochs`， `eta_min=1e-6`。 |
| Batch Size | 8 | 综合考虑模型复杂度和GPU显存（如RTX 4090 24GB）。 |
| 训练轮数 | 150 | 确保充分收敛。 |
| 损失函数 | $\mathcal{L} = \mathcal{L}\_{dice} + \mathcal{L}\_{bce} + 0.1 \times \mathcal{L}\_{contrast}$ | 分割损失（Dice Loss + BCE Loss）+ 对比损失（InfoNCE）。 |
| 骨干网络 | ResNet50 | 预训练于ImageNet，作为图像特征提取器，平衡性能和效率。 |
| 预训练来源 | torchvision | 标准ImageNet预训练权重。 |

## 6. 核心代码逻辑步骤

### Step 1: 数据加载与弱监督候选生成
**目的**：加载图像和真值（仅用于10%的标注样本），并为所有训练图像（包括未标注的90%）生成初始建筑物候选区域提议。

**实现要点**：
- 实现一个自定义PyTorch Dataset，能按指定比例（10%）随机加载带有真值的样本和仅加载图像的样本。
- **候选生成**：使用一个轻量级预训练模型（如使用少量标注数据微调的U-Net）或经典的图像处理算法（如基于NDVI或纹理的阈值分割+形态学后处理）对输入图像生成一个低置信度的二值掩码。此掩码作为“噪声候选”。
- 将候选掩码转换为连通组件，每个连通组件作为一个候选区域（节点）的初始掩码。

**伪代码**：
```python
class WeakSupervisedCandidateGenerator(nn.Module):
    def __init__(self, pretrained_ckpt_path):
        super().__init__()
        self.cnn = smp.Unet('resnet18', classes=1) # 轻量级网络
        if pretrained_ckpt_path:
            self.cnn.load_state_dict(torch.load(pretrained_ckpt_path))

    def forward(self, image):
        with torch.no_grad():
            logits = self.cnn(image).sigmoid()
        # 阈值化并寻找连通域
        binary_mask = (logits > 0.3).cpu().numpy().astype(np.uint8)
        candidates = []
        num_labels, labels = cv2.connectedComponents(binary_mask)
        for i in range(1, num_labels):
            candidate_mask = (labels == i)
            if candidate_mask.sum() > 50: # 面积过滤
                candidates.append(candidate_mask)
        return candidates # List of boolean masks
```

### Step 2: 空间拓扑图构建
**目的**：将每张图像中的候选区域集合构建成一个图 `G=(V, E)`。

**实现要点**：
- **节点（V）**：每个候选区域对应一个节点。节点特征`v_i` = [中心点坐标(x, y)， 区域面积， 候选掩码的平均RGB特征， CNN骨干网络提取的区域特征向量]。
- **边（E）**：基于两种策略构建无向边：
    1. **K近邻（KNN）**：根据节点中心点的欧氏距离，为每个节点连接其最近的`k=10`个节点。
    2. **特征相似性**：如果两个节点特征向量（如CNN特征）的余弦相似度大于阈值`θ=0.7`，则添加一条边。
- 最终图的邻接矩阵`A`是两种策略的并集。

**伪代码**：
```python
import torch_geometric as tg
def build_spatial_graph(candidates, image_features):
    node_features = []
    node_positions = []
    for cand_mask in candidates:
        pos = compute_centroid(cand_mask)
        area = cand_mask.sum()
        rgb_feat = image[cand_mask].mean(dim=0)
        cnn_feat = image_features[cand_mask].mean(dim=0) # 从骨干网络中间层提取
        feat = torch.cat([pos, area.unsqueeze(0), rgb_feat, cnn_feat])
        node_features.append(feat)
        node_positions.append(pos)
    node_features = torch.stack(node_features)
    # KNN边
    pos_tensor = torch.stack(node_positions)
    knn_edge_index = tg.nn.knn_graph(pos_tensor, k=10)
    # 特征相似性边
    sim_matrix = F.cosine_similarity(node_features.unsqueeze(1), node_features.unsqueeze(0), dim=-1)
    sim_edge_index = (sim_matrix > 0.7).nonzero().t()
    # 合并边
    edge_index = torch.cat([knn_edge_index, sim_edge_index], dim=1).unique(dim=1)
    data = tg.data.Data(x=node_features, pos=pos_tensor, edge_index=edge_index, candidate_masks=candidates)
    return data
```

### Step 3: 双流GNN模型设计
**目的**：设计一个GNN模型，同时学习节点的局部外观特征和全局拓扑关系，并通过对比学习加强拓扑表示。

**实现要点**：
- **局部特征流**：一个简单的多层感知机（MLP）直接处理初始节点特征`v_i`。
- **拓扑特征流**：一个2层的图卷积网络（GCN或GAT），聚合邻居信息，输出拓扑感知的节点表示`z_i`。
- **双流融合**：将局部特征`v_i'`和拓扑特征`z_i`拼接或相加，得到最终的节点表示`h_i`。
- **对比学习头**：在拓扑特征流后添加一个投影头`g(·)`（小型MLP），将`z_i`映射到对比学习空间。对于每个节点，定义**正样本**为其在欧氏空间和特征空间上的最近邻节点，**负样本**为批次中其他图像的节点。使用InfoNCE损失。

**伪代码**：
```python
class DualStreamGNN(nn.Module):
    def __init__(self, node_dim, hidden_dim):
        super().__init__()
        self.local_mlp = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU())
        self.gnn = tg.nn.GCNConv(hidden_dim, hidden_dim)
        self.projection_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 128))

    def forward(self, data):
        local_feat = self.local_mlp(data.x)
        topo_feat = F.relu(self.gnn(local_feat, data.edge_index))
        # 用于分割的融合特征
        fused_feat = local_feat + topo_feat
        # 用于对比学习的投影
        contrastive_proj = self.projection_head(topo_feat)
        return fused_feat, contrastive_proj
```

### Step 4: 图到像素的解码与融合
**目的**：将GNN更新后的节点表示`h_i`反投影回图像空间，并与CNN骨干网络的多尺度特征融合，生成最终的分割图。

**实现要点**：
- **节点特征反投影**：每个节点有其对应的初始候选掩码。将节点的`h_i`特征复制到该掩码覆盖的所有像素位置，形成一个稀疏的特征图`F_graph`。
- **CNN特征金字塔**：从ResNet50骨干网络的不同阶段（如C2, C3, C4, C5）提取多尺度特征图。
- **特征融合解码器**：设计一个类似FPN或U-Net解码器的结构。将`F_graph`与相应尺度的CNN特征图拼接，通过卷积层逐步上采样和融合，最终输出像素级预测logits。

**伪代码**：
```python
class GraphPixelDecoder(nn.Module):
    def __init__(self, cnn_channels, gnn_hidden_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(cnn_channels[3] + gnn_hidden_dim, 256, 3, padding=1)
        # ... 更多上采样和卷积层

    def forward(self, cnn_features, node_features, candidate_masks, img_size):
        graph_feat_map = torch.zeros(gnn_hidden_dim, img_size[0], img_size[1]).to(node_features.device)
        for i, mask in enumerate(candidate_masks):
            graph_feat_map[:, mask] = node_features[i].unsqueeze(1) # 反投影
        # 将graph_feat_map与CNN最深层的特征拼接
        x = torch.cat([cnn_features[3], graph_feat_map], dim=1)
        x = F.relu(self.conv1(x))
        x = F.interpolate(x, scale_factor=2, mode='bilinear')
        # ... 与更浅层特征融合并继续上采样
        final_logits = self.final_conv(x)
        return final_logits
```

### Step 5: 端到端训练循环
**目的**：整合所有模块，实现完整的训练流程，包括有监督损失和自监督对比损失的计算。

**实现要点**：
- **监督信号**：仅对那10%有标注的样本计算分割损失（Dice + BCE）。
- **自监督信号**：对所有样本（100%）的图数据计算对比损失（InfoNCE）。
- **梯度流**：候选生成器在训练初期可固定，后期可进行微调。
- **训练策略**：采用“预热”策略，前10个epoch只训练CNN骨干和分割头，然后解冻GNN和对比学习头进行联合训练。

**伪代码**：
```python
for epoch in range(total_epochs):
    for (image, mask_labeled) in dataloader: # mask_labeled可能为None
        # 1. 生成候选图
        candidate_data_list = candidate_generator(image)
        # 2. 提取CNN特征 (骨干网络)
        cnn_feats = cnn_backbone(image)
        # 3. 构建图并经过GNN
        fused_node_feats_list = []
        contrastive_proj_list = []
        for cnn_feat, cand_data in zip(cnn_feats, candidate_data_list):
            cand_data = cand_data.to(device)
            cnn_node_feat = extract_roi_feature(cnn_feat, cand_data.candidate_masks)
            cand_data.x = torch.cat([cand_data.x, cnn_node_feat], dim=-1)
            fused_feat, contr_proj = gnn_model(cand_data)
            fused_node_feats_list.append(fused_feat)
            contrastive_proj_list.append(contr_proj)
        # 4. 解码得到最终预测
        pred = decoder(cnn_feats, fused_node_feats_list, candidate_data_list, image.shape[2:])
        # 5. 计算损失
        loss_supervised = 0
        if mask_labeled is not None:
            loss_supervised = dice_loss(pred, mask_labeled) + bce_loss(pred, mask_labeled)
        loss_contrastive = info_nce_loss(contrastive_proj_list, temperature=0.1) # 跨图对比
        loss = loss_supervised + 0.1 * loss_contrastive
        # 6. 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## 7. 消融实验设计

| 实验名称 | 修改内容 | 预期影响 |
|----------|----------|----------|
| **Ablation 1: w/o Graph Branch** | 移除整个双流GNN模块。仅使用候选生成和CNN解码器（即Step 3的`fused_feat = local_feat`）。 | IoU预计下降3-5%。FPO显著下降。证明拓扑建模的有效性。 |
| **Ablation 2: w/o Contrastive Learning** | 移除对比学习损失（`λ_contrast = 0`）。 | IoU预计下降1-2%，边界IoU和FPO可能轻微下降。证明自监督信号对学习拓扑有帮助。 |
| **Ablation 3: Graph Construction** | 将图构建简化为仅使用KNN（移除特征相似性边）。 | IoU可能轻微下降0.5-1%，在建筑密度不均区域表现可能变差。证明多模态边构建的必要性。 |
| **Ablation 4: Candidate Quality** | 使用更弱的候选生成器（如简单的颜色阈值）。 | 整体性能（IoU， F1）将严重依赖候选质量，性能可能大幅下降。证明鲁棒的候选生成是基础。 |
| **Ablation 5: Full Supervision Upper Bound** | 使用我们的方法，但用100%的标注数据训练（包含监督损失）。 | 预期达到或略微超过标准全监督U-Net/DeepLabV3+的性能，证明我们框架在全监督设定下也有效。 |

## 8. 预期结果

### 8.1 定量预期（在Inria验证集上）
| 方法 | IoU (%) | F1 (%) | Boundary IoU (%) | FPO |
|------|---------|--------|------------------|-----|
| **U-Net (100% Data) [Full]** | 78.5 | 87.0 | 65.0 | 0.72 |
| **DeepLabV3+ (100% Data) [Full]** | 79.2 | 87.5 | 66.0 | 0.73 |
| **U-Net (10% Data) [Baseline]** | 68.0 | 79.0 | 52.0 | 0.65 |
| **CPS (10% Data) [SOTA Semi]** | 73.5 | 83.5 | 58.0 | 0.68 |
| **Ours (10% Data) [Proposed]** | **75.0-76.5** | **84.5-86.0** | **60.0-62.0** | **0.75-0.78** |
| **Ours w/o Graph (10% Data)** | 71.0 | 81.0 | 55.0 | 0.66 |

### 8.2 定性预期
- **规则建筑群**：在居民区、工业园区等建筑排列整齐的区域，我们的方法提取的建筑轮廓更规整，行列对齐感更强，错误连接（粘连）更少。
- **边界清晰度**：由于GNN能利用周围建筑的上下文，单个建筑的边界，特别是阴影遮挡或纹理模糊处的边界，预测得更准确。
- **小建筑与密集区域**：在建筑密集的城区，我们的方法能更好地分离相邻的小建筑，减少漏检。
- **失败案例**：在建筑分布极其不规则（如散落式村落）或候选生成完全失败（无提议）的区域，性能提升可能有限。

## 9. 实验注意事项
- **关键超参数**：图构建中的K值、相似度阈值`θ`，对比损失权重`λ_contrast`，候选生成阈值需要在小验证集上进行网格搜索。
- **计算效率**：图构建和GNN前向传播可能成为瓶颈。需要对大批次中的图进行打包（`tg.data.Batch`），并考虑设置候选区域的最大数量。
- **拓扑规则性指标（FPO）定义**：
  1. 对预测结果进行骨架化或提取建筑轮廓多边形。
  2. 计算所有多边形主方向（如长轴方向）的分布一致性（如方差）。
  3. 在局部邻域内，计算多边形中心点排列的网格匹配度（如与理想网格的偏移距离）。
  4. 将方向一致性和排列规则性结合为一个0-1的分数。**需要实现一个可复现的脚本**。
- **候选生成的鲁棒性**：这是整个方法的基石。若初始候选召回率过低，则后续GNN无法补救。建议结合多种低层次特征（颜色、边缘、纹理）和预训练模型的弱输出。
- **与现有半监督方法对比**：除了CPS，还应考虑与CutMix, ST++等方法在相同数据设定下对比，以全面证明优势。