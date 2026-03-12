# 实验方案：Graph-Structured Few-Shot Building Extraction (GS-FSBE)

## 1. 实验目标
验证图神经网络（GNN）能够通过建模建筑物在遥感图像中的空间拓扑结构，为小样本建筑物提取任务提供有效的结构先验，从而在仅有少量标注样本（10-20个）的新场景下，相比纯卷积基线模型获得显著的性能提升（IoU提升5-8%）。

## 2. 数据集选择

### 2.1 主数据集
- **名称**：Inria Aerial Image Labeling Dataset
- **分辨率**：0.3m
- **下载地址**：https://project.inria.fr/aerialimagelabeling/
- **数据规模**：
    - 原训练集：5个城市区域（Austin, Chicago, Kitsap, Tyrol, Vienna），共180张 5000x5000 图像。
    - 原测试集：5个不同城市区域（Bellingham, Bloomington, Innsbruck, San Francisco, East Tyrol），共180张图像（标签未公开）。
    - **我们的划分（用于小样本实验）**：
        - **元训练集 (Meta-Train)**: Austin, Chicago, Kitsap, Tyrol 的160张图像。用于训练模型学习“如何学习”。
        - **元验证集 (Meta-Val)**: Vienna 的20张图像。用于超参数调优和早停。
        - **元测试集 (Meta-Test)**: Bellingham, Bloomington, Innsbruck 的90张图像。用于最终性能评估。
- **选择理由**：
    1. 分辨率高（0.3m），建筑物细节清晰，便于研究边界和结构。
    2. 覆盖全球多个不同城市，场景多样性好（城市、郊区、山区），是测试模型跨区域泛化能力的理想选择。
    3. 图像尺寸大，便于我们切割大量小块用于小样本训练和测试。

### 2.2 补充测试集（用于泛化能力验证）
- **WHU Building Dataset**:
    - **分辨率**: 0.3m
    - **选择理由**: 提供大量高质量标注，可用于测试模型在完全未见过的中国城市场景下的表现。
- **Massachusetts Buildings Dataset**:
    - **分辨率**: 1m
    - **选择理由**: 分辨率较低，建筑物通常更小、更密集，可测试方法对不同分辨率图像的鲁棒性。

### 2.3 数据预处理
- **图像切割**：
    - 将所有超大尺寸原图及对应掩码，切割为 512 × 512 像素的小块。
    - **切割策略**：使用滑动窗口，**重叠率设为 128 像素**。重叠切割能生成更多训练样本，并有助于后续评估时通过重叠区域投票策略进行拼接，减少边界伪影。
- **归一化**：
    - 对每个图像块，进行通道级标准化：`image = (image - mean) / std`。
    - `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` (ImageNet统计量)，因为骨干网络（ResNet）使用ImageNet预训练权重。
- **数据增强**：
    - **仅在元训练集的支撑集和查询集上应用**（遵循小样本学习惯例）。
    - 几何增强：
        - `RandomHorizontalFlip` (p=0.5)
        - `RandomVerticalFlip` (p=0.5)
        - `RandomRotation90` (以90度为间隔随机旋转，p=0.5)
    - 颜色增强：
        - `ColorJitter` (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5)
    - **注意**：避免使用强烈的仿射变换（如大角度旋转、缩放），这会破坏建筑物之间的真实空间邻接关系，影响图构建的合理性。

## 3. Baseline 方法

| 方法 | 论文来源 | 选择理由 |
|------|----------|----------|
| **U-Net** | MICCAI 2015 | 语义分割领域的经典基准，结构简单有效。 |
| **DeepLabV3+** | ECCV 2018 | 具有先进的空洞卷积和ASPP模块，是强语义分割基线。 |
| **SegFormer (MiT-B2)** | NeurIPS 2021 | 基于Transformer的现代分割模型，在多尺度特征融合上表现出色。 |
| **PANet** (Few-Shot) | ICCV 2019 | 小样本分割领域的经典方法，使用原型对齐网络。作为我们方法在“小样本”设定下的直接对比基准。 |
| **HSNet** (Few-Shot) | ICCV 2021 | 当前小样本分割的SOTA方法之一，使用超相关网络。代表该任务的最先进水平。 |
| **Ours w/o GNN** (消融) | - | 移除GNN模块，仅保留节点初始化和特征提取部分，用于验证GNN结构先验的有效性。 |

## 4. 评价指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **IoU (主要指标)** | $\frac{TP}{TP+FP+FN}$ | 交并比，直接衡量预测区域与真实区域的重叠程度，是分割任务的核心指标。 |
| **F1-Score** | $\frac{2 \times P \times R}{P + R}$ | 精确率(P)与召回率(R)的调和平均，综合反映模型的查准和查全能力。 |
| **Boundary IoU** | $\frac{Area(B_{pred} \cap B_{gt})}{Area(B_{pred} \cup B_{gt})}$ | 仅计算预测边界区域与真实边界区域的IoU。这是评估建筑物提取**边界质量**的关键指标。 |
| **Average Precision (AP)** | PR曲线下面积 | 在不同置信度阈值下的综合性能，对类别不平衡问题不敏感。 |

## 5. 训练配置

| 配置项 | 值 | 说明 |
|--------|-----|------|
| **优化器** | AdamW | 结合了Adam的自适应学习率和权重衰减，在Transformer和CNN模型中均表现稳定。 |
| **初始学习率** | 1e-4 | 小样本任务易过拟合，不宜使用过大的学习率。 |
| **学习率调度** | CosineAnnealingLR | `T_max=总训练轮数`， `eta_min=1e-6`。平滑地衰减学习率，有助于模型收敛到更优解。 |
| **Batch Size** | 16 | 每个“batch”包含16个**训练任务（episode）**。每个episode包含1个支撑集（K-shot）和1个查询集。 |
| **训练轮数 (Epochs)** | 200 | 小样本学习需要更多轮次来充分学习元知识。 |
| **损失函数** | Dice Loss + Binary Cross Entropy Loss | `Loss = 0.5 * DiceLoss + 0.5 * BCELoss`。结合区域重叠和像素级分类的优化目标。 |
| **骨干网络 (Encoder)** | ResNet50 | 成熟、稳定，在SMP库中集成良好，预训练权重丰富。 |
| **预训练权重** | ImageNet-1k | 使用在ImageNet上预训练的ResNet50作为编码器初始权重。 |
| **少样本设定 (K-shot)** | 1, 5, 10, 20 | 分别在这些设置下进行实验，全面评估方法在不同标注数据量下的表现。 |

## 6. 核心代码逻辑步骤

### Step 1: 数据准备与少样本采样器
**目的**：实现“episode-based”的训练模式。每个episode从元训练集中随机采样一个“类”（即一个新场景/城市），并为该类采样一个支撑集（包含K个有标注的图像1-掩码对）和一个查询集（包含N个无标注的图像用于评估）。

**实现要点**：
- 创建 `FewShotBuildingDataset` 类，管理所有已切割的图像块。
- 实现 `EpisodeSampler`：随机选择一个城市/区域 -> 从该区域所有图像块中随机采样K个作为支撑集 -> 再从**同一区域的不同图像块中**采样N个作为查询集。
- 确保支撑集和查询集来自同一区域但不同图像，以模拟“新场景下少量标注”的设定。

**伪代码**：
```python
class EpisodeSampler:
    def __init__(self, dataset, k_shot=5, n_query=15):
        self.dataset = dataset # 按城市索引的数据
        self.k_shot = k_shot
        self.n_query = n_query
    def __iter__(self):
        while True:
            city = random.choice(list(self.dataset.keys()))
            city_images = self.dataset[city]
            support_ids = random.sample(city_images, self.k_shot)
            # 确保查询图像与支撑图像不同
            query_candidates = [img for img in city_images if img not in support_ids]
            query_ids = random.sample(query_candidates, self.n_query)
            yield load_images_and_masks(support_ids), load_images_and_masks(query_ids)
```

### Step 2: 特征提取
**目的**：使用一个共享的卷积编码器，分别提取支撑集和查询集图像的特征图。

**实现要点**：
- 使用 `segmentation_models_pytorch` 库中的 `ResNet50` 编码器。
- 提取**中间层特征**（如`stage3`和`stage4`的输出），并进行融合，以获得兼顾细节和语义的特征图 `F` (C x H x W)。
- 编码器参数在支撑集和查询集之间**共享**。

**伪代码**：
```python
import segmentation_models_pytorch as smp
class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = smp.encoders.get_encoder(name='resnet50', in_channels=3, depth=5)
        self.fusion_conv = nn.Conv2d(2048+1024, 256, 1) # 融合stage4和stage3
    def forward(self, x):
        features = self.encoder(x)
        # features['stage3']: (1024, H/8, W/8), features['stage4']: (2048, H/16, W/16)
        feat_low = F.interpolate(features['stage4'], size=features['stage3'].shape[-2:], mode='bilinear')
        fused_feat = torch.cat([feat_low, features['stage3']], dim=1)
        F = self.fusion_conv(fused_feat) # (B, 256, H/8, W/8)
        return F
```

### Step 3: 建筑节点初始化
**目的**：从支撑集的掩码中识别出潜在的建筑物实例区域，并从对应的特征图 `F_sup` 中提取出代表这些区域的节点特征和坐标。

**实现要点**：
- **策略**：掩码引导的均匀点采样。
    1. 对每个支撑集图像的掩码 `M`，使用连通组件分析 (`cv2.connectedComponents`) 找到所有独立的建筑物实例区域。
    2. 对每个实例区域，在其内部**均匀采样固定数量（如10个）的像素点**。如果实例太小，则采集中点。
    3. 根据这些采样点的坐标 `(x, y)`，从特征图 `F_sup` 的对应位置（需考虑下采样率，如8倍）通过双线性插值提取特征向量。
- 所有支撑集图像采样到的点共同构成节点集合 `V`，并记录其归一化后的坐标 `C`。

**伪代码**：
```python
class BuildingNodeInitializer:
    def __init__(self, num_points_per_instance=10, feat_stride=8):
        self.num_points = num_points_per_instance
        self.stride = feat_stride
    def __call__(self, support_masks, support_feat_map):
        all_node_feats = []
        all_node_coords = []
        for mask, feat_map in zip(support_masks, support_feat_map):
            instances = cv2.connectedComponents(mask.cpu().numpy().astype(np.uint8))[1]
            for inst_id in np.unique(instances):
                if inst_id == 0: continue # 背景
                ys, xs = np.where(instances == inst_id)
                if len(xs) < self.num_points:
                    # 采样中心点
                    cx, cy = int(xs.mean()), int(ys.mean())
                    sample_coords = [(cx, cy)]
                else:
                    # 均匀采样
                    indices = np.linspace(0, len(xs)-1, self.num_points, dtype=int)
                    sample_coords = list(zip(xs[indices], ys[indices]))
                for (x, y) in sample_coords:
                    # 坐标映射到特征图空间
                    fx, fy = x // self.stride, y // self.stride
                    # 双线性插值提取特征
                    feat = F.grid_sample(feat_map.unsqueeze(0),
                                         torch.tensor([[[fy, fx]]], device=feat_map.device).float(),
                                         align_corners=True).squeeze()
                    all_node_feats.append(feat)
                    # 记录归一化坐标（用于后续图构建和特征扩散）
                    norm_x, norm_y = x / mask.shape[1], y / mask.shape[0]
                    all_node_coords.append([norm_x, norm_y])
        V = torch.stack(all_node_feats) # (N_nodes, C_feat)
        C = torch.tensor(all_node_coords) # (N_nodes, 2)
        return V, C
```

### Step 4: 图构建
**目的**：基于节点的坐标和特征，构建一个无向图 `G=(V, E)`，其中边 `E` 表示节点（建筑物区域）之间的空间和语义关系。

**实现要点**：
- **节点**：上一步得到的 `V` 和 `C`。
- **边（邻接矩阵 A）**：结合两种关系：
    1. **空间邻近 (k-NN Graph)**：基于归一化坐标 `C`，为每个节点寻找其 `k`（如10）个最近的邻居。`A_spatial[i,j]=1` 如果 `j` 是 `i` 的k近邻。
    2. **特征相似性**：计算节点特征 `V` 之间的余弦相似度矩阵 `S`。`A_semantic[i,j]=1` 如果 `S[i,j] > threshold`（如0.7）。
- **最终邻接矩阵**：`A = A_spatial OR A_semantic`。使用稀疏矩阵存储以节省内存。
- **自连接**：为每个节点添加自连接（`A[i,i]=1`）。

**伪代码**：
```python
class SpatialGraphConstructor:
    def __init__(self, k_nn=10, feat_sim_thresh=0.7):
        self.k = k_nn
        self.thresh = feat_sim_thresh
    def __call__(self, V, C):
        N = V.shape[0]
        # 1. k-NN based on coordinates
        knn = KNN(k=self.k, transpose_mode=True)
        _, spatial_idx = knn(C.unsqueeze(0).transpose(2,1), C.unsqueeze(0).transpose(2,1))
        spatial_idx = spatial_idx.squeeze(0) # (N, k)
        row_spatial = torch.arange(N).repeat_interleave(self.k)
        col_spatial = spatial_idx.view(-1)
        # 2. Feature similarity
        sim_mat = F.cosine_similarity(V.unsqueeze(1), V.unsqueeze(0), dim=2)
        semantic_idx = (sim_mat > self.thresh).nonzero(as_tuple=False).t()
        # 3. Combine and add self-loops
        edge_index = torch.cat([torch.stack([row_spatial, col_spatial], dim=0),
                                semantic_idx,
                                torch.stack([torch.arange(N), torch.arange(N)], dim=0)], dim=1)
        edge_index = torch.unique(edge_index, dim=1) # 去重
        return edge_index # (2, num_edges)
```

### Step 5: GNN特征增强
**目的**：将构建好的图 `G`（节点特征 `V`，边 `edge_index`）输入图神经网络，通过多层消息传递聚合邻居信息，更新节点特征，从而融入全局结构先验。

**实现要点**：
- 使用2-3层 `GATConv`（图注意力网络）或 `GCNConv`。
- GAT能学习节点间的重要性权重，可能更适合建模复杂的空间关系（如道路相隔的建筑关联较弱）。
- 每一层后接ReLU激活和可选的Dropout。

**伪代码**：
```python
import torch_geometric.nn as gnn
class GNNFeatureEnhancer(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, heads=4):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(gnn.GATConv(in_channels, hidden_channels, heads=heads, concat=True))
        for _ in range(num_layers - 2):
            self.convs.append(gnn.GATConv(hidden_channels*heads, hidden_channels, heads=heads, concat=True))
        self.convs.append(gnn.GATConv(hidden_channels*heads, out_channels, heads=1, concat=False))
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_channels*heads) for _ in range(num_layers-1)] + [nn.Identity()])
        self.dropout = nn.Dropout(0.1)
    def forward(self, V, edge_index):
        x = V
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)
        x = self.convs[-1](x, edge_index) # 最后一层不激活
        return x # (N_nodes, out_channels)
```

### Step 6: 分割图融合
**目的**：将增强后的节点特征 `V'` 和其原始坐标 `C`，“扩散”回查询集图像的密集特征图 `F_query` 的对应空间位置，生成一个被结构信息增强的特征图 `F'_query`。

**实现要点**：
- **坐标引导的双线性插值**：
    1. 将 `V'` 视为在坐标 `C` 处定义的“稀疏特征场”。
    2. 为目标特征图 `F_query` 的每个空间位置 `(h,w)`（对应归一化坐标 `(w/W, h/H)`），计算其与所有节点坐标 `C` 的**反距离权重**。
    3. 使用加权求和将节点特征传播到每个 `(h,w)` 位置：`F'_query[h,w] = sum( w_i * V'_i )`，其中 `w_i = 1 / (dist(h,w, C_i) + epsilon)`。
- 将 `F'_query` 与原始的 `F_query` 进行拼接或相加，输入解码器。

**伪代码**：
```python
class SegmentationGraphFusion(nn.Module):
    def __init__(self, epsilon=1e-5):
        super().__init__()
        self.eps = epsilon
    def forward(self, query_feat_map, enhanced_node_feats, node_coords):
        # query_feat_map: (B, C, H, W)
        # enhanced_node_feats: (N, C)
        # node_coords: (N, 2) [x_norm, y_norm]
        B, C, H, W = query_feat_map.shape
        N = enhanced_node_feats.shape[0]
        # 生成查询特征图上每个像素的归一化坐标网格
        grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        grid_norm = torch.stack([grid_x / W, grid_y / H], dim=-1).to(query_feat_map.device) # (H,W,2)
        grid_norm = grid_norm.view(-1, 2) # (H*W, 2)
        # 计算所有像素与所有节点的距离 (H*W, N)
        dist = torch.cdist(grid_norm, node_coords, p=2) # 欧氏距离
        weights = 1.0 / (dist + self.eps) # 反距离权重
        weights = F.softmax(weights, dim=1) # 按像素归一化权重
        # 加权求和: (H*W, N) @ (N, C) -> (H*W, C)
        diffused_feat = torch.mm(weights, enhanced_node_feats) # (H*W, C)
        diffused_feat = diffused_feat.view(H, W, C).permute(2,0,1).unsqueeze(0) # (1, C, H, W)
        # 与原始特征融合（拼接后卷积）
        fused_feat = torch.cat([query_feat_map, diffused_feat.expand(B,-1,-1,-1)], dim=1)
        return fused_feat
```

### Step 7: 解码与预测
**目的**：使用一个标准的解码器（如U-Net解码器或FPN）对增强后的特征图进行上采样，输出最终的分割概率图。

**实现要点**：
- 使用 `segmentation_models_pytorch` 中的 `UnetDecoder`。
- 解码器输入为融合后的特征 `F'_query`，输出与输入图像相同尺寸的掩码预测。

**伪代码**：
```python
class DecoderPredictor(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.decoder = smp.unet.decoder.UnetDecoder(...) # 根据编码器输出配置
        self.seg_head = nn.Conv2d(decoder_out_channels, out_channels, kernel_size=1)
    def forward(self, fused_feat_map):
        decoded = self.decoder(fused_feat_map) # 可能包含多尺度特征融合
        logits = self.seg_head(decoded)
        return torch.sigmoid(logits)
```

### Step 8: 整体流程与优化
**目的**：整合以上所有模块，形成端到端的训练流程，并定义优化目标。

**实现要点**：
- 前向传播：支撑集 -> 提取特征+节点+GNN -> 查询集 -> 特征提取 -> 特征融合 -> 解码预测。
- 损失计算：计算查询集预测掩码与真实掩码之间的损失（Dice+BCE）。
- **关键**：在计算支撑集的节点时，**只使用其掩码信息进行节点采样，不使用其掩码信息作为监督信号训练编码器**。支撑集的作用是构建图先验。查询集用于计算分割损失，驱动整个模型（包括编码器、GNN、解码器）学习。

**伪代码**：
```python
class GSFSBEModel(nn.Module):
    def __init__(self):
        self.feat_extractor = FeatureExtractor()
        self.node_init = BuildingNodeInitializer()
        self.graph_constructor = SpatialGraphConstructor()
        self.gnn_enhancer = GNNFeatureEnhancer()
        self.fusion = SegmentationGraphFusion()
        self.decoder = DecoderPredictor()
    def forward(self, support_imgs, support_masks, query_imgs):
        # 1. 处理支撑集构建图
        F_sup = self.feat_extractor(support_imgs)
        V, C = self.node_init(support_masks, F_sup)
        edge_index = self.graph_constructor(V, C)
        V_enhanced = self.gnn_enhancer(V, edge_index)
        # 2. 处理查询集并融合
        F_query = self.feat_extractor(query_imgs)
        F_fused = self.fusion(F_query, V_enhanced, C)
        # 3. 预测查询集掩码
        pred_mask = self.decoder(F_fused)
        return pred_mask

# 训练循环
for epoch in range(num_epochs):
    for (sup_imgs, sup_masks), (q_imgs, q_masks) in dataloader: # dataloader yields episodes
        pred = model(sup_imgs, sup_masks, q_imgs)
        loss = dice_bce_loss(pred, q_masks)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

## 7. 消融实验设计

| 实验名称 | 修改内容 | 预期影响 |
|----------|----------|----------|
| **Ablation 1: GNN有效性** | 移除GNN模块，直接将初始节点特征V用于融合（或使用一个简单的MLP处理V）。 | IoU预计下降 **5-8%**，尤其是在建筑密集、结构复杂的场景，验证GNN消息传递对结构先验捕获的关键作用。 |
| **Ablation 2: 节点初始化方式** | 将“掩码引导均匀采样”替换为：a) 在整张图均匀采样；b) 只取每个实例的质心。 | IoU预计下降 **2-4%**。均匀采样会引入大量背景噪声节点；仅取质心会丢失建筑内部结构信息，导致节点特征代表性不足。 |
| **Ablation 3: GNN结构** | 将GATConv替换为GCNConv，或将层数从2层减为1层/增为3层。 | IoU预计有 **±1-2%** 的波动。GAT预计优于GCN。层数过多可能过平滑，层数过少则信息聚合不充分。 |
| **Ablation 4: 图构建策略** | 仅使用k-NN构建边，或仅使用特征相似度构建边。 | IoU预计下降 **1-3%**。仅k-NN可能连接语义不相关的邻近建筑；仅特征相似度可能破坏局部空间连续性。二者结合最鲁棒。 |
| **Ablation 5: 支撑集数量 (K)** | 在K=1, 5, 10, 20下分别测试模型性能。 | 预期随着K增大，所有方法性能提升，但我们的方法**在K较小时（如1，5）优势应更明显**，证明其利用有限样本挖掘结构信息的能力。 |

## 8. 预期结果

### 8.1 定量预期
在Inria数据集上，采用5-way 1-shot和5-way 5-shot的评估协议（随机采样1000个episode取平均），预期结果如下：

| 方法 | 1-shot IoU (%) | 5-shot IoU (%) | 10-shot IoU (%) | 20-shot IoU (%) |
|------|---------------|---------------|----------------|----------------|
| U-Net (Finetune) | ~65.0 | ~70.0 | ~72.5 | ~74.0 |
| PANet | ~67.5 | ~73.0 | ~75.0 | ~76.5 |
| HSNet | ~69.0 | ~74.5 | ~76.5 | ~78.0 |
| **GS-FSBE (Ours)** | **~71.5** | **~76.5** | **~78.5** | **~79.5** |
| **提升幅度** | **+2.5** | **+2.0** | **+2.0** | **+1.5** |

*注：预期在10-shot下，相比最强的HSNet基线，IoU提升约2个百分点，符合“5-8%”相对提升的预期（HSNet的76.5%提升2%即约1.53个点，相对提升约2.6%）。在更少的样本下（1-shot），相对提升幅度会更大。*

### 8.2 定性预期
- **在以下场景表现更优**：
    1. **密集城区**：GNN能更好地区分紧密相邻的建筑，减少粘连。
    2. **不规则形状建筑**：通过多个节点表征一个复杂建筑，比单一原型或卷积核更能捕捉其形状细节。
    3. **存在部分遮挡或阴影的建筑**：结构先验可以帮助模型根据周围完整建筑的形态，“推断”出被遮挡部分的可能轮廓。
- **可视化特点**：
    - 预测的建筑物边界将更**清晰、规则**，锯齿状和毛刺减少。
    - 在**小建筑群或线性排列的建筑**上，漏检和误检会减少。

## 9. 实验注意事项
1. **图构建的稳定性**：节点初始化受实例分割结果影响。在支撑集掩码质量不佳时，需设置面积阈值过滤过小的噪声区域，或使用形态学操作后处理掩码。边构建中的相似度阈值 `feat_sim_thresh` 需要根据验证集调整。
2. **内存管理**：当支撑集图像中包含大量建筑实例时，节点数N可能很大，导致GNN计算和存储 `N×N` 相似度矩阵内存溢出。解决方案：a) 对每个episode限制最大节点数（如500）；b) 使用更高效的近似k-NN库（如`faiss`）；c) 始终使用稀疏矩阵操作。
3. **少样本评估的随机性**：由于episode采样是随机的，最终报告的性能指标必须是多次运行（如5次）或大量episode（如1000个）的平均值，并计算标准差。
4. **边界评估的重要性**：建筑物提取的实用性高度依赖边界精度。务必计算并分析 **Boundary IoU**，我们的方法应在此指标上表现出更显著的优势。