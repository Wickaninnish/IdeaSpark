"""Technology transfer patterns library."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TransferPattern:
    """A technology transfer pattern."""
    source_domain: str
    method_name: str
    description: str
    applicable_painpoints: list[str]  # Keywords
    example_application: str
    key_insight: str
    target_disciplines: list[str] = field(default_factory=list)  # 空列表=通用，适用所有学科


# Pre-defined transfer patterns
TRANSFER_PATTERNS = [
    # NLP → CV
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Transformer / Self-Attention",
        description="Transformer架构通过自注意力机制捕获序列中的长距离依赖关系",
        applicable_painpoints=["多尺度", "全局上下文", "特征融合"],
        example_application="将数据单元序列化后通过自注意力机制捕获全局依赖关系，适用于分割、检测等任务",
        key_insight="目标的空间分布可以视为二维序列，全局注意力有助于建模远距离依赖和上下文关系",
        target_disciplines=[],
    ),
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Prompt Learning / Prefix Tuning",
        description="通过学习可调提示向量来适配预训练模型到下游任务",
        applicable_painpoints=["小样本", "跨域泛化", "参数效率"],
        example_application="为每个目标域学习特定的视觉提示，实现少样本跨域适配",
        key_insight="域间差异可以通过轻量级提示来适配，无需重新训练整个模型",
        target_disciplines=[],
    ),
    TransferPattern(
        source_domain="Natural Language Processing",
        method_name="Masked Language Modeling",
        description="通过预测被遮蔽token来进行自监督预训练",
        applicable_painpoints=["自监督", "预训练", "标注成本"],
        example_application="遮蔽图像patch进行重建，学习目标的结构先验",
        key_insight="目标的固有结构特征使得遮蔽预测任务可以有效学习语义表示",
        target_disciplines=[],
    ),
    
    # Medical Imaging → Remote Sensing
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="U-Net / Encoder-Decoder",
        description="编码器-解码器结构，通过跳跃连接保留多尺度细节",
        applicable_painpoints=["边界", "细节", "多尺度"],
        example_application="改进的U-Net用于高分辨率目标边界精细分割",
        key_insight="医学影像中的精细分割与各领域的边界提取任务有相似的精度要求",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="Attention U-Net",
        description="在跳跃连接中加入注意力门控，聚焦于相关区域",
        applicable_painpoints=["小目标", "漏检", "注意力"],
        example_application="注意力门控帮助模型聚焦于小型目标区域",
        key_insight="注意力机制可以抑制背景干扰，提高小目标检测率",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Medical Image Analysis",
        method_name="Boundary-aware Loss",
        description="结合区域损失和边界损失的混合目标函数",
        applicable_painpoints=["边界", "锯齿", "精度"],
        example_application="将医学影像中的边界距离损失应用于目标边缘优化",
        key_insight="边界损失可以直接优化目标轮廓的几何精度",
        target_disciplines=["remote_sensing"],
    ),
    
    # Generative Models → Segmentation
    TransferPattern(
        source_domain="Image Generation",
        method_name="Diffusion Models",
        description="通过迭代去噪过程从噪声生成高质量图像",
        applicable_painpoints=["边界", "细节", "优化", "锯齿"],
        example_application="将边界优化建模为条件扩散过程，逐步精细化目标边缘",
        key_insight="扩散过程的迭代细化特性与边界优化的渐进式改进需求天然契合",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Image Generation",
        method_name="GAN-based Refinement",
        description="使用生成对抗网络进行图像细化和超分辨率",
        applicable_painpoints=["分辨率", "细节", "边界"],
        example_application="使用GAN对粗略分割结果进行边界精细化",
        key_insight="判别器可以学习真实目标边界的分布特性",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Image Generation",
        method_name="VAE Latent Space",
        description="变分自编码器学习数据的低维潜在表示",
        applicable_painpoints=["泛化", "表征学习", "不确定性"],
        example_application="在潜在空间进行目标形状的插值和生成",
        key_insight="目标的结构特性使其在潜在空间更容易建模",
        target_disciplines=[],
    ),
    
    # Video Understanding → Multi-temporal
    TransferPattern(
        source_domain="Video Understanding",
        method_name="Temporal Attention",
        description="跨帧注意力机制捕获时序动态变化",
        applicable_painpoints=["多时相", "变化检测", "时序"],
        example_application="用于多时相数据的目标变化检测",
        key_insight="时间维度的注意力可以有效捕获目标的出现、消失和变化",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Video Understanding",
        method_name="Optical Flow / Motion",
        description="估计帧间像素级运动以理解场景变化",
        applicable_painpoints=["变化检测", "对齐", "配准"],
        example_application="用于多时相数据的几何配准和变化区域定位",
        key_insight="光流思想可以帮助处理多时相数据的配准误差",
        target_disciplines=["remote_sensing"],
    ),
    
    # Graph Neural Networks
    TransferPattern(
        source_domain="Graph Learning",
        method_name="Graph Neural Networks",
        description="在图结构数据上进行消息传递和特征聚合",
        applicable_painpoints=["空间关系", "拓扑", "实例分割"],
        example_application="将目标建模为图节点，学习目标间的空间关系",
        key_insight="目标的空间分布具有拓扑结构特征，适合图建模",
        target_disciplines=[],
    ),
    TransferPattern(
        source_domain="Graph Learning",
        method_name="Graph Attention Networks",
        description="在图上应用注意力机制进行自适应邻域聚合",
        applicable_painpoints=["上下文", "邻域", "关系建模"],
        example_application="对相邻目标应用注意力，处理密集目标粘连问题",
        key_insight="注意力可以学习哪些邻近目标的特征对当前目标分割最有帮助",
        target_disciplines=[],
    ),
    
    # Foundation Models
    TransferPattern(
        source_domain="Foundation Models",
        method_name="SAM (Segment Anything Model)",
        description="通用分割基础模型，支持点、框等多种提示方式",
        applicable_painpoints=["泛化", "交互式", "零样本"],
        example_application="将SAM适配到特定领域任务，实现零样本或少样本分割",
        key_insight="SAM的通用分割能力可以通过领域适配迁移到各专业场景",
        target_disciplines=["remote_sensing"],
    ),
    TransferPattern(
        source_domain="Foundation Models",
        method_name="CLIP Vision-Language",
        description="视觉-语言对齐模型，学习跨模态表示",
        applicable_painpoints=["语义理解", "跨模态", "零样本"],
        example_application="使用文本描述引导目标分割，如通过语义描述指定分割对象",
        key_insight="语言描述可以提供额外的语义信息帮助区分不同类型的目标",
        target_disciplines=[],
    ),
    
    # State Space Models
    TransferPattern(
        source_domain="Sequence Modeling",
        method_name="Mamba / State Space Models",
        description="高效序列建模方法，具有线性时间复杂度，相比Transformer的二次复杂度更适合处理长序列或高分辨率特征图",
        applicable_painpoints=["效率", "长距离依赖", "计算成本", "超高分辨率", "实时处理"],
        example_application="在1024×1024超高分遥感影像的语义分割中使用VMamba代替ViT编码器，显著降低推理时间同时保持精度",
        key_insight="Mamba的线性复杂度特别适合遥感超高分辨率场景；在token数量>1024时明显优于Transformer；可直接替换ViT编码器无需修改解码器",
        target_disciplines=[],
    ),
    
    # 3D Point Cloud → Remote Sensing
    TransferPattern(
        source_domain="3D Computer Vision",
        method_name="LiDAR-RGB Fusion Network",
        description="结合LiDAR点云的高度信息与RGB影像的纹理信息，通过多尺度特征对齐实现高精度目标提取",
        applicable_painpoints=["多模态融合", "高度估计", "边界", "不规则形状"],
        example_application="使用DSM配准后的LiDAR高度梯度信息约束建筑物边界位置，改进密集城区提取效果",
        key_insight="LiDAR的高度梯度可直接约束边界位置；RGB提供纹理线索区分目标类型；两者互补性强",
        target_disciplines=["remote_sensing"],
    ),
    
    # Multimodal Learning → Remote Sensing
    TransferPattern(
        source_domain="Vision-Language Models",
        method_name="Cross-Modal Feature Alignment",
        description="通过对比学习和注意力机制将RGB、SAR、HSI等不同模态的特征空间对齐，实现多源数据融合",
        applicable_painpoints=["多模态融合", "跨传感器泛化", "特征对齐"],
        example_application="设计SAR-RGB对齐模块，利用对比学习使两种模态在同一特征空间中学习互补表示",
        key_insight="不同模态间的物理差异需要显式对齐策略；对比学习可在无配对数据情况下实现特征对齐",
        target_disciplines=["remote_sensing"],
    ),
    
    # Self-Supervised Learning → Remote Sensing
    TransferPattern(
        source_domain="Self-Supervised Learning",
        method_name="SSL Pretraining for Remote Sensing",
        description="在大规模无标注遥感数据上进行自监督预训练（MAE/SimCLR/DINO），学习通用表示后微调",
        applicable_painpoints=["标注成本", "小样本", "跨域泛化", "预训练"],
        example_application="在百万级Sentinel-2无标注影像上预训练ViT，再在少量标注数据上微调获得高精度分割模型",
        key_insight="遥感领域存在海量无标注数据，自监督预训练可大幅减少标注需求；预训练模型跨区域迁移更鲁棒",
        target_disciplines=["remote_sensing"],
    ),
    
    # Model Compression → Edge Deployment
    TransferPattern(
        source_domain="Model Compression",
        method_name="Knowledge Distillation",
        description="使用大型教师模型蒸馏知识到轻量级学生模型，在保持精度的同时降低计算成本",
        applicable_painpoints=["计算效率", "实时处理", "边缘设备", "模型压缩"],
        example_application="将SegFormer-B5教师模型蒸馏到轻量级学生网络，在无人机边缘设备上实现实时遥感分割",
        key_insight="知识蒸馏可以用较小的计算代价换取大部分精度；遥感边缘应用对推理效率需求日增",
        target_disciplines=["remote_sensing"],
    ),
    
    # Vision-Language Prompting → Zero-Shot
    TransferPattern(
        source_domain="Vision-Language Models",
        method_name="VLM Prompt Engineering",
        description="利用CLIP或多模态大模型的视觉-语言对齐能力，通过文本提示实现零样本/少样本遥感任务",
        applicable_painpoints=["零样本", "小样本", "跨域泛化", "新类别识别"],
        example_application="使用CLIP的语言-视觉对齐，通过文本描述直接进行遥感场景分类或目标检测，无需微调",
        key_insight="多模态模型学到的跨域语义对齐可用文本指导空间理解；对新类别/新区域快速适应优势明显",
        target_disciplines=["remote_sensing"],
    ),
    
    # Reinforcement Learning → Active Annotation
    TransferPattern(
        source_domain="Reinforcement Learning",
        method_name="Active Learning for Annotation",
        description="使用强化学习或不确定性框架让模型主动选择最有标注价值的样本，降低标注成本",
        applicable_painpoints=["标注成本", "小样本", "数据效率"],
        example_application="基于模型预测不确定性的主动学习策略，优先标注边界困难样本，用20%标注量达到80%全量精度",
        key_insight="强化学习的决策机制适合样本选择策略；专注高价值样本可显著降低总标注成本",
        target_disciplines=["remote_sensing"],
    ),
    
    # Contrastive Learning → Change Detection
    TransferPattern(
        source_domain="Contrastive Learning",
        method_name="Temporal Contrastive Learning",
        description="在多时相遥感数据上应用对比学习，通过最大化变化/不变区域的特征差异学习判别性表示",
        applicable_painpoints=["变化检测", "时序依赖", "自监督"],
        example_application="对同一区域不同时期的影像对应用对比损失，使模型学会区分真正变化与季节/光照变化",
        key_insight="多时相数据中的时间对比是天然的正负样本来源；对比学习可在无变化标注时学习判别特征",
        target_disciplines=["remote_sensing"],
    ),
    
    # Depth Estimation → Height Prediction
    TransferPattern(
        source_domain="3D Vision / Depth Estimation",
        method_name="Monocular Height Prediction",
        description="从单张遥感影像预测高度图/DSM，无需立体对或LiDAR数据",
        applicable_painpoints=["高度估计", "3D重建", "数据缺失"],
        example_application="基于Depth Anything等深度基础模型，从单张高分影像预测建筑物相对高度用于城市建模",
        key_insight="深度估计的迁移学习可从有限遥感3D标注中学习；可作为LiDAR缺失时的DSM替代方案",
        target_disciplines=["remote_sensing"],
    ),

    # Federated Learning → Privacy-Sensitive Domains
    TransferPattern(
        source_domain="Distributed Systems",
        method_name="Federated Learning",
        description="联邦学习通过在本地训练、仅共享模型梯度的方式实现多方数据协作，原始数据不出本地，适用于医疗、金融等隐私敏感场景",
        applicable_painpoints=["标注稀缺", "隐私保护", "数据孤岛", "多中心数据分布偏移"],
        example_application="多家医院联合训练病灶检测模型，各院影像数据保留本地，仅上传模型更新梯度，最终聚合得到泛化能力更强的全局模型",
        key_insight="数据不动模型动，梯度聚合代替数据共享；跨中心的分布差异可通过个性化联邦（如FedProx）进一步缓解",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Meta-Learning → Few-Shot Adaptation
    TransferPattern(
        source_domain="Learning Theory",
        method_name="Meta-Learning / Few-Shot Learning",
        description="元学习通过在大量异构任务上训练，使模型学会如何快速学习，从而在新任务上仅需少量样本即可快速适配",
        applicable_painpoints=["小样本学习", "低资源语言", "罕见疾病样本极端稀缺"],
        example_application="使用MAML在多种遥感场景分类任务上元训练，当遇到新地物类别时仅需5-10张样本即可完成高精度适配",
        key_insight="跨任务共享的元知识（初始化参数或优化策略）可显著加快新任务的学习速度，特别适合样本获取代价极高的专业领域",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Neural Architecture Search → Efficient Design
    TransferPattern(
        source_domain="AutoML",
        method_name="Neural Architecture Search (NAS)",
        description="自动化搜索最优网络结构，利用进化算法、强化学习或可微分搜索替代人工设计，在精度与效率的帕累托前沿上找到最优架构",
        applicable_painpoints=["计算效率", "实时性-精度权衡"],
        example_application="针对遥感目标检测的边缘部署需求，在搜索空间中自动发现满足延迟约束且精度最优的轻量级骨干网络",
        key_insight="NAS将架构设计转化为优化问题，可在约束条件下系统性探索比人工设计更优的结构，尤其适合资源受限的部署场景",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision"],
    ),

    # Causal Inference → Generalization
    TransferPattern(
        source_domain="Statistics / Causal Reasoning",
        method_name="Causal Inference",
        description="因果推断通过区分相关关系与因果关系，发现驱动预测的稳定因果特征，提升模型在分布偏移下的泛化能力和可解释性",
        applicable_painpoints=["跨域泛化", "可解释性", "域泛化"],
        example_application="使用因果干预（do-calculus）消除训练数据中背景纹理等虚假相关特征，使分类器在跨地区遥感场景中泛化更稳定",
        key_insight="因果特征比统计相关特征更稳定，因果模型在域外分布上的泛化更可靠；反事实推断还可以为模型决策提供可解释依据",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Contrastive Learning → Universal Representation
    TransferPattern(
        source_domain="Self-Supervised Learning",
        method_name="Contrastive Learning",
        description="对比学习通过构建正负样本对，使模型学习语义相似样本彼此靠近、不相似样本相互远离的特征空间，无需人工标注即可获得通用表征",
        applicable_painpoints=["开放世界识别", "小样本学习", "自监督学习"],
        example_application="在海量无标注遥感影像上使用SimCLR预训练视觉编码器，构建通用表征后仅需少量标注即可微调到目标检测或变化检测任务",
        key_insight="对比学习学到的特征空间中语义相似样本聚集，有利于小样本识别和开放集识别；时间对比是多时相数据的天然正负样本来源",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Continual Learning → Incremental Update
    TransferPattern(
        source_domain="Lifelong Learning",
        method_name="Continual Learning",
        description="持续学习通过弹性权重巩固、记忆回放等机制解决灾难性遗忘问题，使模型在不断吸收新知识的同时保留已有能力",
        applicable_painpoints=["增量学习灾难性遗忘", "知识时效性衰减"],
        example_application="遥感地物分类模型在接收新地区标注数据时使用EWC约束关键参数更新，在学习新地物类别的同时不遗忘旧类别的识别能力",
        key_insight="保护旧任务关键参数或回放旧样本可实现增量更新；持续学习尤其适合标注数据随时间流式增长的动态应用场景",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Mixture of Experts → Scalable Computation
    TransferPattern(
        source_domain="Conditional Computation",
        method_name="Mixture of Experts (MoE)",
        description="混合专家模型通过稀疏门控机制将输入路由到少数专家子网络，在大幅扩展模型参数容量的同时保持与稠密模型相当的推理计算成本",
        applicable_painpoints=["推理效率", "计算效率", "上下文窗口限制"],
        example_application="在大型遥感基础模型中将标准FFN替换为MoE层，使模型容量提升8倍而推理FLOPs仅增加约20%，适合多地物类别联合学习",
        key_insight="稀疏激活使参数扩展与计算成本解耦；专家分工有助于模型学习不同类型任务的专业特征，提升多任务学习能力",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # RAG → Knowledge-Augmented Generation
    TransferPattern(
        source_domain="Information Retrieval",
        method_name="Retrieval-Augmented Generation (RAG)",
        description="检索增强生成将向量检索系统与生成模型结合，在推理时动态注入相关外部知识，显著提升事实准确性并缓解模型幻觉",
        applicable_painpoints=["事实一致性(幻觉)", "大模型幻觉控制", "知识时效性衰减"],
        example_application="构建领域论文知识库，在生成研究报告时实时检索最相关的参考文献并注入上下文，使生成内容有据可查且紧跟领域最新进展",
        key_insight="外部检索可动态补充模型参数知识的不足；将知识存储在可更新的检索库中比重新训练模型成本低得多，且知识可随时维护",
        target_disciplines=["nlp"],
    ),

    # Multimodal Alignment → Cross-Modal Understanding
    TransferPattern(
        source_domain="Representation Learning",
        method_name="Multimodal Alignment",
        description="多模态对齐通过对比学习或跨注意力机制将不同模态（图像、文本、点云、高光谱等）的特征映射到统一表征空间，实现跨模态理解与融合",
        applicable_painpoints=["多源数据融合", "多模态融合", "跨模态理解"],
        example_application="将光学、SAR、高光谱三种遥感模态对齐到统一特征空间，在任意模态缺失的情况下仍能保持稳定的分类和分割性能",
        key_insight="统一表征空间使模型能在任意模态组合下保持稳定推理；模态对齐还能利用数据丰富模态弥补稀缺模态的不足",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision"],
    ),

    # Diffusion Models for Data Augmentation
    TransferPattern(
        source_domain="Generative Models",
        method_name="Diffusion Models for Data Augmentation",
        description="利用条件扩散模型生成多样且高保真的训练样本，有效扩充稀缺类别数据，缓解类别不平衡和小样本学习问题",
        applicable_painpoints=["标注成本", "类别不平衡", "小样本学习"],
        example_application="对医学影像中罕见病灶类别使用条件扩散模型生成与真实分布一致的增强样本，将少数类从数十张扩充到数千张，显著提升召回率",
        key_insight="扩散模型生成的样本在真实性和多样性上优于传统增强方法；条件控制可精准生成特定类别和属性的样本以补充训练集短板",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision"],
    ),

    # NeRF → 3D Scene Understanding
    TransferPattern(
        source_domain="3D Rendering",
        method_name="Neural Radiance Fields (NeRF)",
        description="神经辐射场用隐式神经网络表示3D场景的体密度和辐射场，从稀疏2D视角重建完整3D结构，支持新视角合成和精细几何理解",
        applicable_painpoints=["3D数据处理", "几何畸变", "3D点云稀疏性"],
        example_application="利用少量无人机航拍视角重建城市密集建筑群的精细3D模型，用于建筑物高度估计和立面分析，无需昂贵LiDAR设备",
        key_insight="隐式神经表示对稀疏输入的补全能力优于显式3D重建；NeRF可作为LiDAR点云稀疏区域的几何先验补充",
        target_disciplines=["remote_sensing", "computer_vision"],
    ),

    # Test-Time Adaptation → Distribution Shift
    TransferPattern(
        source_domain="Domain Adaptation",
        method_name="Test-Time Adaptation (TTA)",
        description="测试时自适应在推理阶段利用目标域测试数据的自监督信号（如熵最小化、一致性正则）动态调整模型参数，无需目标域标注即可应对分布偏移",
        applicable_painpoints=["跨域泛化", "跨设备域漂移", "多中心数据分布偏移"],
        example_application="遥感分割模型部署到新传感器时，利用目标图像的BatchNorm统计量和熵最小化损失在线更新归一化层参数，快速适应新传感器响应特性",
        key_insight="无标注的测试时自适应利用目标域自身统计信息缩小分布差距；轻量级参数更新（仅BN/LayerNorm）可在推理延迟可接受范围内完成适配",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision"],
    ),

    # Parameter-Efficient Fine-Tuning
    TransferPattern(
        source_domain="Transfer Learning",
        method_name="Parameter-Efficient Fine-Tuning (PEFT/LoRA)",
        description="参数高效微调通过在预训练大模型中插入低秩适配器（LoRA）、前缀向量（Prefix Tuning）等轻量模块，仅训练极少量新增参数即可将大模型精准适配到专业下游任务",
        applicable_painpoints=["基础模型适应", "计算效率", "专业领域适应"],
        example_application="在SAM或ViT-Huge等大型视觉基础模型中插入LoRA层，仅用少量遥感标注数据微调0.1%的参数，即可使通用模型在遥感分割任务上达到全量微调的精度",
        key_insight="大模型已具备丰富的通用视觉知识，低秩适配器只需在该知识上叠加任务偏置；LoRA的低秩假设在实践中对大多数下游任务成立",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision", "nlp"],
    ),

    # Model Quantization and Distillation → Edge Deployment
    TransferPattern(
        source_domain="Model Compression",
        method_name="Model Quantization and Distillation",
        description="模型量化将权重和激活值从FP32降至INT8/INT4，知识蒸馏将大型教师模型的软标签知识迁移到轻量学生模型，两者协同实现在严苛资源约束下的高质量模型部署",
        applicable_painpoints=["计算效率", "实时性-精度权衡", "术中实时推理延迟"],
        example_application="将高精度医学图像分割模型通过INT8量化+教师-学生蒸馏压缩至可在移动超声设备上实时运行，推理速度提升4倍，精度损失小于1%",
        key_insight="量化降低内存占用和计算开销，蒸馏通过软标签保留模型精度，两者相辅相成；量化感知训练可进一步弥补量化误差",
        target_disciplines=["remote_sensing", "medical_imaging", "computer_vision"],
    ),
]


class TechTransferLibrary:
    """Library of technology transfer patterns."""
    
    def __init__(self):
        """Initialize the library."""
        self.patterns = {p.method_name: p for p in TRANSFER_PATTERNS}
        
        # Load dynamic patterns from external file
        self._load_dynamic_patterns()
    
    def _load_dynamic_patterns(self) -> None:
        """Load dynamically discovered patterns from data/catalogs/dynamic_patterns.json."""
        try:
            from ideaspark.config.settings import get_settings
            settings = get_settings()
            dynamic_path = settings.dynamic_patterns_path
            
            if not dynamic_path.exists():
                return
            
            import json
            with open(dynamic_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            loaded = 0
            for item in data.get("patterns", []):
                method_name = item.get("method_name", "")
                if not method_name or method_name in self.patterns:
                    continue
                
                pattern = TransferPattern(
                    source_domain=item.get("source_domain", "Unknown"),
                    method_name=method_name,
                    description=item.get("description", ""),
                    applicable_painpoints=item.get("applicable_painpoints", []),
                    example_application=item.get("example_application", ""),
                    key_insight=item.get("key_insight", ""),
                    target_disciplines=item.get("target_disciplines", []),
                )
                self.patterns[pattern.method_name] = pattern
                loaded += 1
            
            if loaded > 0:
                import logging
                logging.getLogger(__name__).info(
                    f"Loaded {loaded} dynamic transfer patterns from {dynamic_path}"
                )
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Failed to load dynamic patterns: {e}"
            )
    
    def get_all_patterns(self) -> list[TransferPattern]:
        """Get all transfer patterns."""
        return list(self.patterns.values())
    
    def get_by_domain(self, domain: str) -> list[TransferPattern]:
        """Get patterns from a specific source domain."""
        return [p for p in self.patterns.values() if domain.lower() in p.source_domain.lower()]
    
    def get_for_painpoint(self, keywords: list[str]) -> list[TransferPattern]:
        """Get patterns applicable to given pain point keywords."""
        results = []
        keywords_lower = [k.lower() for k in keywords]

        for pattern in self.patterns.values():
            for applicable in pattern.applicable_painpoints:
                if any(kw in applicable.lower() for kw in keywords_lower):
                    results.append(pattern)
                    break

        return results

    def rank_for_painpoint(
        self,
        painpoint_text: str,
        keywords: Optional[list[str]] = None,
        top_k: int = 5,
        discipline_id: Optional[str] = None,
    ) -> list[TransferPattern]:
        """M4: Rank transfer patterns by semantic relevance to a pain point.

        Scores each candidate pattern by cosine similarity between the pain
        point description and the pattern's key_insight + applicable_painpoints
        text, using the shared embedding model. Falls back gracefully to lexical
        keyword matching (get_for_painpoint) when embeddings are unavailable.

        Args:
            painpoint_text: Free-text description of the pain point.
            keywords: Optional keywords for the lexical fallback.
            top_k: Number of patterns to return.
            discipline_id: If given, restrict candidates to this discipline.

        Returns:
            Patterns ranked by relevance (most relevant first). Never empty
            unless the library itself is empty.
        """
        if discipline_id:
            candidates = self.get_for_discipline(discipline_id)
        else:
            candidates = list(self.patterns.values())
        if not candidates:
            return []

        text = (painpoint_text or "").strip()
        if not text:
            return self._lexical_or_all(keywords, candidates, top_k)

        try:
            import numpy as np

            from ideaspark.knowledge.vectorstore import get_embedding_model
            model = get_embedding_model()

            query_emb = model.encode(text, normalize_embeddings=True)
            scored: list[tuple[float, TransferPattern]] = []
            for pattern in candidates:
                pattern_text = (
                    f"{pattern.key_insight} "
                    f"{' '.join(pattern.applicable_painpoints)} "
                    f"{pattern.description}"
                )
                pat_emb = model.encode(pattern_text, normalize_embeddings=True)
                sim = float(np.dot(query_emb, pat_emb))
                scored.append((sim, pattern))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [p for _, p in scored[:top_k]]
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Embedding-based pattern ranking unavailable ({e}); "
                f"falling back to keyword match"
            )
            return self._lexical_or_all(keywords, candidates, top_k)

    @staticmethod
    def _lexical_or_all(
        keywords: Optional[list[str]],
        candidates: list[TransferPattern],
        top_k: int,
    ) -> list[TransferPattern]:
        """Keyword-match fallback that never returns empty when candidates exist."""
        if keywords:
            kws = [k.lower() for k in keywords]
            matched = []
            for pattern in candidates:
                if any(
                    any(kw in ap.lower() for kw in kws)
                    for ap in pattern.applicable_painpoints
                ):
                    matched.append(pattern)
            if matched:
                return matched[:top_k]
        return candidates[:top_k]
    
    def get_for_discipline(self, discipline_id: str) -> list[TransferPattern]:
        """Get patterns applicable to a specific discipline.
        
        Returns patterns where target_disciplines is empty (universal)
        or contains the given discipline_id.
        """
        return [
            p for p in self.patterns.values()
            if not p.target_disciplines or discipline_id in p.target_disciplines
        ]
    
    def get_random_pattern(self, exclude: Optional[list[str]] = None) -> TransferPattern:
        """Get a random pattern, optionally excluding some."""
        import random
        
        exclude = exclude or []
        candidates = [p for p in self.patterns.values() if p.method_name not in exclude]
        
        return random.choice(candidates) if candidates else random.choice(list(self.patterns.values()))
    
    def get_pattern(self, method_name: str) -> Optional[TransferPattern]:
        """Get a specific pattern by method name."""
        return self.patterns.get(method_name)
    
    def get_domains(self) -> list[str]:
        """Get list of all source domains."""
        return list(set(p.source_domain for p in self.patterns.values()))
    
    def format_for_prompt(self, patterns: list[TransferPattern]) -> str:
        """Format patterns for inclusion in LLM prompt."""
        lines = []
        for p in patterns:
            lines.append(f"### {p.method_name}")
            lines.append(f"**来源领域**: {p.source_domain}")
            lines.append(f"**方法描述**: {p.description}")
            lines.append(f"**适用场景**: {', '.join(p.applicable_painpoints)}")
            lines.append(f"**应用示例**: {p.example_application}")
            lines.append(f"**核心洞察**: {p.key_insight}")
            lines.append("")
        
        return "\n".join(lines)

    def generate_patterns_for_direction(
        self, research_direction: str, llm
    ) -> list[TransferPattern]:
        """
        使用 LLM 基于研究方向动态生成技术迁移方案。
        
        实现双重知识源策略：内置模式作为基础，AI 生成的模式作为补充。
        
        Args:
            research_direction: 用户输入的研究方向
            llm: LLM client instance (DeepSeekClient or compatible)
            
        Returns:
            List of AI-generated TransferPattern objects
        """
        import json
        import logging
        import re
        
        logger = logging.getLogger(__name__)
        
        if not llm:
            logger.warning("No LLM configured for transfer pattern generation")
            return []
        
        # 获取已有方法名用于去重
        existing_methods = list(self.patterns.keys())
        existing_text = ", ".join(existing_methods[:10])
        
        prompt = f"""你是一位跨领域技术迁移专家。请针对以下研究方向，设计3-5个创新的技术迁移方案。

研究方向：{research_direction}

已有的迁移模式（请勿重复）：
{existing_text}

要求：
1. 每个方案应从不同的源领域迁移技术
2. 方案应具有创新性和可行性
3. 需要解释迁移的核心洞察

请以JSON格式输出：
{{
  "patterns": [
    {{
      "source_domain": "源领域名称",
      "method_name": "技术方法名称（英文）",
      "description": "方法描述（中文，50-100字）",
      "applicable_painpoints": ["适用痛点关键词1", "适用痛点关键词2"],
      "example_application": "在目标研究方向中的应用示例（中文）",
      "key_insight": "迁移的核心洞察（中文）"
    }}
  ]
}}"""
        
        try:
            from ideaspark.llm.base import Message
            
            messages = [
                Message(role="system", content="你是跨领域技术迁移专家，擅长发现不同领域间的技术关联并设计创新的迁移方案。"),
                Message(role="user", content=prompt),
            ]
            
            response = llm.chat(messages, temperature=0.7)
            
            # Parse response
            json_match = re.search(r'\{[\s\S]*\}', response.content)
            if not json_match:
                logger.warning("No JSON found in LLM response for transfer patterns")
                return []
            
            data = json.loads(json_match.group())
            
            generated = []
            for item in data.get("patterns", []):
                method_name = item.get("method_name", "")
                # 去重检查
                if method_name in self.patterns:
                    continue
                
                pattern = TransferPattern(
                    source_domain=item.get("source_domain", "Unknown"),
                    method_name=method_name,
                    description=item.get("description", ""),
                    applicable_painpoints=item.get("applicable_painpoints", []),
                    example_application=item.get("example_application", ""),
                    key_insight=item.get("key_insight", ""),
                )
                # 添加到内存中的 patterns 字典
                self.patterns[pattern.method_name] = pattern
                generated.append(pattern)
            
            logger.info(f"AI generated {len(generated)} transfer patterns for: {research_direction}")
            return generated
            
        except Exception as e:
            logger.error(f"Error generating transfer patterns: {e}")
            return []
