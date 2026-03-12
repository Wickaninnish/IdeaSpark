# 实验方案：VAE-based Boundary Disentanglement for Building Extraction

## 1. 实验目标
通过设计一个结合变分自编码器（VAE）潜在空间解耦和边界细化的模型，验证“VAE的潜在空间能够有效学习并分离粘连建筑物的几何形状表示，从而显著提升密集区域建筑物分割的边界精度”这一核心假设。

## 2. 数据集选择

### 2.1 主数据集
- **名称**：Inria Aerial Image Labeling Dataset
- **分辨率**：0.3m
- **下载地址**：[https://project.inria.fr/aerialimagelabeling/](https://project.inria.fr/aerialimagelabeling/)
- **数据规模**：
  - 训练集：180张 5000×5000 图像，覆盖5个城市（360图块，每张图像切割为5个区域）。
  - 测试集：未公开标注的90张图像（建议使用官方的在线评估服务器，或使用已公开的验证集，如将Austin的5张图像作为本地验证集）。
- **选择理由**：
  1. **公开且权威**：广泛用于建筑物分割研究的基准数据集。
  2. **场景多样**：覆盖城市、郊区、乡村等多种场景，包含大量密集和粘连的建筑物。
  3. **高分辨率**：0.3m分辨率能清晰展示建筑物边界细节，适合边界精化研究。

### 2.2 补充数据集（用于泛化性测试）
- **WHU Building Dataset**：用于预训练或额外的泛化能力验证。
- **Massachusetts Buildings Dataset**：用于测试模型在不同数据分布下的表现。

### 2.3 数据预处理
- **图像切割**：将原始大图切割为 512×512 的图块，**重叠率为 128 像素**。在测试时同样采用重叠切割，预测结果使用加权平均进行拼接以避免接缝。
- **归一化**：对RGB三通道进行归一化，使用 ImageNet 的均值和标准差：`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`。
- **数据增强**（仅应用于训练集）：
  - **几何增强**：
    - `RandomHorizontalFlip` (p=0.5)
    - `RandomVerticalFlip` (p=0.5)
    - `RandomRotation90` (p=0.5)
  - **颜色增强**：
    - `ColorJitter` (brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5)
  - **弹性形变**（针对边界）：
    - 使用 `albumentations.ElasticTransform` (alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.3) 来模拟建筑物的形变和边界不规则性。
  - **混合增强**：
    - 使用 `albumentations.Compose` 组合上述增强，确保对图像和掩码进行同步变换。
  - **边界感知增强**：对二进制掩码进行距离变换或形态学操作（如腐蚀、膨胀），生成用于训练边界细化网络的**边界权重图**或**边界真值**。

## 3. Baseline 方法

| 方法 | 论文来源 | 选择理由 |
|------|----------|----------|
| **U-Net** | MICCAI 2015 | 语义分割的经典基线，结构简单高效，是众多改进的起点。 |
| **DeepLabV3+** | ECCV 2018 | 具有强大的多尺度上下文感知能力（ASPP模块），是处理尺度变化的强基线。 |
| **SegFormer** | NeurIPS 2021 | 基于Transformer的轻量级分割网络，代表当前视觉Transformer在分割任务上的先进水平。 |
| **BuildFormer** | CVPR 2023 | 专为遥感建筑物提取设计的最新SOTA方法，融合了窗口注意力机制，是直接相关的强对比基线。 |

## 4. 评价指标

| 指标 | 公式 | 说明 |
|------|------|------|
| **IoU (Intersection over Union)** | $IoU = \frac{TP}{TP + FP + FN}$ | 交并比，评估整体分割区域重叠度的主要指标。 |
| **F1-Score** | $F1 = \frac{2 \times Precision \times Recall}{Precision + Recall}$ | 精确率与召回率的调和平均，综合评估分割性能。 |
| **Boundary IoU** | $BoundaryIoU = \frac{TP_{bdry}}{TP_{bdry} + FP_{bdry} + FN_{bdry}}$ | **核心指标**。在预测掩码和真值掩码的**边界区域**（通过形态学膨胀定义，如使用3像素宽度的边界）计算IoU，直接评估边界精度。 |
| **Boundary F1-Score** | 同F1公式，应用于边界像素。 | 边界精度评估的另一个常用指标。 |
| **推理时间 (FPS)** | - | 在标准硬件（如NVIDIA V100）上测试，评估模型效率。 |

## 5. 训练配置

| 配置项 | 值 | 说明 |
|--------|-----|------|
| **框架** | PyTorch 1.13+ | |
| **优化器** | AdamW | 对权重衰减处理更优，有助于稳定训练。 |
| **初始学习率** | 1e-4 | |
| **学习率调度** | CosineAnnealingLR | `T_max=epochs`， `eta_min=1e-6`。 |
| **Batch Size** | 8 | 因模型包含VAE和多个模块，参数量较大，需根据显存调整。 |
| **训练轮数** | 200 | 包含VAE预训练和联合微调阶段。 |
| **损失函数** | **组合损失**：$L_{total} = L_{seg} + \beta L_{KL} + \gamma L_{contrast} + \delta L_{boundary}$ | |
| | - $L_{seg}$: Dice Loss + BCE Loss (权重1:1) | 主分割损失。 |
| | - $L_{KL}$: KL Divergence Loss ($\beta = 0.0001$) | VAE正则化损失，初始权重较小，防止后验坍塌。 |
| | - $L_{contrast}$: Supervised Contrastive Loss ($\gamma = 0.1$) | 潜在空间分离模块的核心损失。 |
| | - $L_{boundary}$: Boundary-aware Loss (如加权BCE) ($\delta = 2.0$) | 针对边界像素赋予更高权重的损失。 |
| **骨干网络** | ResNet34 (Encoder部分) | 作为VAE编码器和边界细化网络的特征提取器，在ImageNet上预训练。 |
| **潜在空间维度** | 64 | 平衡表征能力和计算复杂度。 |
| **随机种子** | 42 | 确保实验可复现性。 |

## 6. 核心代码逻辑步骤

### Step 1: 数据加载与增强模块
**目的**：创建可高效加载、预处理和增强数据的数据管道。
**实现要点**：
- 实现自定义`Dataset`类，返回`(image_tensor, mask_tensor, boundary_weight_map)`。
- 使用`albumentations`库实现所有增强操作，确保图像和掩码同步变换。
- 边界权重图生成：对二值掩码计算每个前景像素到最近背景像素的距离（使用`scipy.ndimage.distance_transform_edt`），或进行`(膨胀 - 腐蚀)`操作得到边界区域，并为边界像素分配更高的损失权重。
**伪代码**：
```python
import albumentations as A
from torch.utils.data import Dataset

class BuildingDataset(Dataset):
    def __init__(self, img_paths, mask_paths, is_train=True):
        self.is_train = is_train
        if is_train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ColorJitter(p=0.5),
                A.ElasticTransform(p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
            ])
        else:
            self.transform = A.Normalize(...)
    def __getitem__(self, idx):
        image = cv2.imread(img_paths[idx])[..., ::-1] # BGR->RGB
        mask = cv2.imread(mask_paths[idx], 0) / 255.0
        augmented = self.transform(image=image, mask=mask)
        image_tensor = torch.from_numpy(augmented['image']).permute(2,0,1).float()
        mask_tensor = torch.from_numpy(augmented['mask']).unsqueeze(0).float()
        boundary_weight = self._compute_boundary_weight(mask_tensor.numpy())
        return image_tensor, mask_tensor, torch.from_numpy(boundary_weight).float()
```

### Step 2: 网络架构定义
**目的**：构建完整的 `BoundaryDisentangleNet`。
**实现要点**：
1. **VAE Shape Encoder-Decoder**:
    - **Encoder (`ResNet34_VAE`)**: 修改ResNet34，将最后的全连接层替换为两个平行的线性层，输出潜在分布的均值(`mu`)和对数方差(`log_var`)。
    - **Reparameterization Trick**: 采样得到潜在向量 `z`。
    - **Decoder**: 由一系列转置卷积层组成，将 `z` 上采样重构为与输入掩码同尺寸的“形状掩码”。
2. **Latent Space Separation Module**:
    - 在训练时，对每个 batch 中的潜在向量 `z` 应用**监督对比损失**。将属于不同建筑物实例（通过连通组件分析获得实例ID）的 `z` 推远，属于同一实例的拉近。
3. **Boundary Refinement Network**:
    - 一个轻量级的U-Net变体，输入为**原始图像特征**（来自VAE Encoder的中间层）和**VAE解码的形状掩码**，输出最终精化的分割掩码。
**伪代码**：
```python
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def encode(self, x):
        features = self.resnet_backbone(x) # 获取最终特征图
        h = F.adaptive_avg_pool2d(features, 1).flatten(1)
        mu, log_var = self.fc_mu(h), self.fc_log_var(h)
        return mu, log_var
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    def decode(self, z):
        # 将z通过全连接层重塑，再经过转置卷积上采样
        ...

class BoundaryDisentangleNet(nn.Module):
    def __init__(self):
        self.vae = VAE()
        self.boundary_refine_net = UNetLight()
    def forward(self, img, mode='train'):
        # 提取图像特征
        img_features = self.vae.resnet_backbone.get_intermediate_layers(img)
        # VAE路径
        mu, log_var = self.vae.encode(img_features[-1])
        z = self.vae.reparameterize(mu, log_var) if mode == 'train' else mu
        shape_mask = self.vae.decode(z)
        # 边界细化路径
        refined_mask = self.boundary_refine_net(torch.cat([img_features[2], shape_mask], dim=1))
        return refined_mask, shape_mask, mu, log_var, z
```

### Step 3: 损失计算与训练步骤
**目的**：实现多任务损失的计算和反向传播。
**实现要点**：
- 在训练循环的每个step中，计算总损失。
- **潜在空间分离损失**：需要从真值掩码中提取实例标签（使用 `skimage.measure.label`），用于构造正负样本对。
**伪代码**：
```python
def compute_loss(pred_mask, gt_mask, shape_mask, mu, log_var, z, instance_labels, boundary_weight):
    # 分割损失
    seg_loss = dice_loss(pred_mask, gt_mask) + bce_loss(pred_mask, gt_mask)
    # KL散度损失
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / mu.size(0)
    # 监督对比损失（在潜在空间z上）
    contrast_loss = supervised_contrastive_loss(z, instance_labels, temperature=0.1)
    # 边界感知损失（对边界区域加权）
    bound_loss = (boundary_weight * bce_loss(pred_mask, gt_mask)).mean()
    total_loss = seg_loss + 0.0001*kl_loss + 0.1*contrast_loss + 2.0*bound_loss
    return total_loss, {'seg': seg_loss, 'kl': kl_loss, 'con': contrast_loss, 'bd': bound_loss}
```

### Step 4: 模型训练与验证循环
**目的**：组织完整的训练流程，包括预训练和联合训练。
**实现要点**：
1. **Stage 1: VAE 预训练**（约50轮）：
    - 仅使用掩码数据，训练VAE编码器和解码器，最小化重构损失（BCE/Dice）和KL损失。
    - **目标**：让VAE学会在潜在空间中编码建筑物的形状信息。
2. **Stage 2: 联合端到端训练**（约150轮）：
    - 加载预训练好的VAE权重，冻结其参数或使用较小的学习率。
    - 联合训练整个网络，优化所有损失。
3. **验证**：每个epoch后在验证集上计算各项指标，保存最佳模型（以Boundary IoU为准）。
**伪代码**：
```python
# 阶段1：VAE预训练
for epoch in range(50):
    for images, masks, _ in train_loader:
        shape_mask, mu, log_var = model.vae(masks) # 用掩码作为VAE输入
        loss = reconstruction_loss(shape_mask, masks) + kl_loss(mu, log_var)
        ...
# 阶段2：联合训练
optimizer = AdamW([{'params': model.vae.parameters(), 'lr': 1e-5},
                   {'params': model.boundary_refine_net.parameters(), 'lr': 1e-4}])
for epoch in range(150):
    for images, masks, boundary_weights in train_loader:
        pred_masks, shape_mask, mu, log_var, z = model(images, mode='train')
        instance_labels = extract_instance_labels(masks) # 离线或在线计算
        loss, loss_dict = compute_loss(pred_masks, masks, shape_mask, mu, log_var, z, instance_labels, boundary_weights)
        loss.backward()
        optimizer.step()
```

### Step 5: 评估与测试
**目的**：对测试集进行预测并计算所有评价指标。
**实现要点**：
- 实现 `evaluate` 函数，计算 IoU, F1, Boundary IoU, Boundary F1。
- 测试时使用滑动窗口重叠预测，并融合结果。
- 生成可视化结果图：包括原始图像、真值掩码、预测掩码、边界对比（用不同颜色高亮错误）。
**伪代码**：
```python
def compute_boundary_iou(pred, gt, dilation_radius=3):
    pred_boundary = dilation(pred, disk(dilation_radius)) ^ pred
    gt_boundary = dilation(gt, disk(dilation_radius)) ^ gt
    intersection = (pred_boundary & gt_boundary).sum()
    union = (pred_boundary | gt_boundary).sum()
    return intersection / (union + 1e-7)

def evaluate(model, dataloader):
    model.eval()
    total_iou, total_biou = 0, 0
    with torch.no_grad():
        for images, masks, _ in dataloader:
            preds, _, _, _, _ = model(images, mode='eval')
            preds_bin = (preds > 0.5).float()
            total_iou += compute_iou(preds_bin, masks)
            total_biou += compute_boundary_iou(preds_bin, masks)
    return total_iou / len(dataloader), total_biou / len(dataloader)
```

### Step 6: 潜在空间可视化与分析（验证假设的关键）
**目的**：直观验证潜在空间是否解耦了不同建筑物的形状。
**实现要点**：
- 使用 t-SNE 或 UMAP 将测试样本的潜在向量 `z` 降维到2D并可视化，用不同颜色标记不同形状类别（如矩形、L形、复杂多边形）或不同的建筑物实例。
- 进行潜在空间插值：在两个不同建筑物的潜在向量之间线性插值，观察解码出的形状如何平滑过渡。
**伪代码**：
```python
# 收集潜在向量和标签
latent_vectors = []
shape_labels = []
for images, masks in val_loader:
    _, _, mu, _ = model.vae.encode(images)
    latent_vectors.append(mu.cpu())
    shape_labels.append(assign_shape_category(masks)) # 根据掩码形状分配标签
latent_vectors = torch.cat(latent_vectors, dim=0)
# t-SNE 可视化
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2)
latent_2d = tsne.fit_transform(latent_vectors.numpy())
plt.scatter(latent_2d[:,0], latent_2d[:,1], c=shape_labels, cmap='tab10', alpha=0.6)
```

## 7. 消融实验设计

| 实验名称 | 修改内容 | 预期影响 |
|----------|----------|----------|
| **Ablation-A (核心模块)** | 移除 **Latent Space Separation Module** (对比损失) | Boundary IoU 预计下降 2-3%。验证该模块对分离粘连建筑物形状的有效性。 |
| **Ablation-B (边界细化)** | 移除 **Boundary Refinement Network**，直接使用VAE解码的`shape_mask`作为最终输出。 | Boundary IoU 预计显著下降 4-5%，整体IoU也会下降。验证边界细化网络对恢复细节的必要性。 |
| **Ablation-C (VAE结构)** | 将VAE替换为普通的自编码器(AE)，移除KL散度和随机性。 | 模型可能过拟合，泛化能力变差，在密集粘连区域性能下降。验证潜在空间概率建模的优势。 |
| **Ablation-D (潜在维度)** | 将潜在空间维度从64改为16或256。 | 维度16可能导致形状信息不足，性能下降；维度256可能引入噪声，增加训练难度，性能可能饱和甚至下降。 |

## 8. 预期结果

### 8.1 定量预期
在Inria验证集上的预期性能（基于现有SOTA方法的性能估算）：
| 方法 | IoU (%) | F1 (%) | Boundary IoU (%) | 参数量 (M) |
|------|---------|--------|------------------|------------|
| U-Net (Baseline) | ~88.0 | ~93.5 | ~70.0 | ~31 |
| DeepLabV3+ | ~89.0 | ~94.0 | ~71.5 | ~59 |
| SegFormer-B1 | ~90.0 | ~94.7 | ~73.0 | ~14 |
| BuildFormer (SOTA) | **~91.5** | **~95.5** | **~75.0** | ~48 |
| **我们的方法 (Ours)** | **91.8 - 92.5** | **95.7 - 96.2** | **78.0 - 80.0** | ~65 |

### 8.2 定性预期
- **在密集城区**：相比基线方法，我们的方法应能更清晰地区分紧密相邻的建筑物，减少“团块”状预测。
- **边界清晰度**：预测掩码的边界应更平滑、更贴近真实建筑物的轮廓，锯齿状和毛刺减少。
- **形状保真度**：对于规则建筑物（如矩形），预测形状的角点应更锐利；对于复杂建筑物，其主体形状应被更好地保留。

## 9. 实验注意事项
1. **VAE训练稳定性**：KL损失权重（$\beta$）是关键超参数。起始值要很小（如1e-6），随着训练逐渐增加（warm-up），防止初始阶段KL项主导导致潜在空间坍缩（后验坍塌）。
2. **分离模块设计**：监督对比损失需要实例级标签。如果数据集中不提供实例标注，需要通过连通组件分析从二值掩码中生成，这对于极度粘连的建筑物可能不准确，是该方法的一个局限。
3. **计算资源**：模型相对复杂，训练需要足够的GPU显存（建议≥ 24GB）。若资源有限，可减小图像尺寸或batch size，或使用梯度累积。
4. **数据增强的重要性**：针对边界的增强（如弹性形变）和边界权重图对于提升边界指标至关重要，需仔细调整参数。
5. **评估公平性**：所有对比方法必须在**完全相同**的数据集划分、预处理和增强策略下进行训练和评估。
6. **随机种子**：所有实验需固定随机种子（如PyTorch、NumPy、Python random），以确保结果可复现。