# SAMA Base 作者源码基线修改说明

> 后续更新：当前采用论文训练超参数（80轮/batch8/lr=5e-5），并在作者文件外接入逐片段激活重计算。
> 显存与包含 SSD 的计算量审计以 [新说明](SAMA_MEMORY_AND_MACS.md) 为准；下文保留首版修改记录。

## 目标与版本

本分支 `sama-author-baseline` 从 `50af581a143b3e09dd71c62c694032049e293ef2` 创建。
按用户最终要求，运行目标为 **Base，K=6、D=128、T=243**，不采用此前准备的 Large。
已有结构沿用作者提供的三个文件；训练、损失和数据配置以仓库原始
`configs/pose3d/MB_train_h36m.yaml` 为基准。

40 轮 P1≈45、P2≈37.5 mm 尚不能证明旧实现中哪一处导致精度差。
本次交付建立可追踪的作者源码基线，不能承诺达到论文精度。
它也不是作者直接提供的完整 Base 工程：作者主文件写死 K=8、D=256，
Base 必须进行下面列出的适配。

## 文件与执行路径

| 文件 | 作用 |
|---|---|
| configs/pose3d/SAMA-author-h36m.yaml | 本分支唯一推荐的作者 Base 训练配置 |
| lib/utils/learning.py | backbone=SAMA_Author 时选择本次模型 |
| lib/model/sama_author/DSTformer.py | 主框架，由作者 DSTformer-sama.py 适配 |
| lib/model/sama_author/mamba2.py | 作者空间 SSI 实现 |
| lib/model/sama_author/mamba2t.py | 作者时间 MSM 实现 |
| tools/check_sama_author.py | 合成输入或本地真实片段的前后向、参数量与更新检查 |
| tools/test_sama_author_training.py | 合成 H36M 数据的训练、评估、保存、继续训练检查 |

原始 `lib/model/DSTformer-sama.py`、`mamba2.py`、`mamba2t.py` 保留。
旧 `SAMA.py`、`sama_ssm.py` 及 SAMA-base-h36m.yaml 仍是历史重构版本；
**启动本次实验必须指定 SAMA-author-h36m.yaml**。

执行顺序保持作者原来的顺序：
输入投影 → 六组 SSI 残差与 MSM 残差 → 六个 stage_st 注意力块 → norm → head。
注意力块内部仍为作者的空间注意力/MLP、时间注意力/MLP。
没有改成每组 Mamba 后立刻接一个注意力块。

## 必须适配及自行设定项

所有本次局部修改均以 AUTHOR-BASE 或 AUTHOR-RUN 注释标记。

| 项目 | 原始源码情况 | 本次处理及依据 |
|---|---|---|
| 层数、宽度 | depth 强制设为 8，Mamba d_model 写死 256 | 按论文 Base K=6、D=128；展开的重复调用改为循环，模块内部不改 |
| 时间 dt 卷积输出 | out_channels=4 | 改为 args.nheads；保留 expand=2、headdim=128，因此 Base 是 2 个头 |
| 输出头 | forward 注释掉 pre_logits，但 head 接收 dim_rep | dim_rep=128，与 D 一致；继续保留未执行的 pre_logits，不擅自启用 |
| SSM 参数初始化 | dt_bias、A_log、D 用 torch.empty 创建，独立文件未赋初值 | 自行补设 dt 对数均匀分布 [0.001,0.1] 的 inverse-softplus，A 为 [1,16] 均匀分布后取 log，D=1 |
| 设备 | segsum 的 mask 强制 .cuda() | 跟随输入 x.device，支持 CPU 及选定 GPU |
| 导入 | 作者主文件依赖原始文件位置 | 改为 sama_author 包内导入 |
| 误续训 | MotionBERT 会自动发现 latest checkpoint | 作者基线要求显式 --resume；避免误加载旧实验 |

初始化是影响优化轨迹的实质设定，不能说已确认与作者实验一致。
没有为了匹配参数量加入新层、调小状态维度、删掉作者模块或改动 MLP ratio。
K=6、D=128 可见论文补充材料的模型规模表；注意力 heads=8 沿用原始 MotionBERT 配置。
空间 Mamba 保留 state=128、expand=2、headdim=64、conv=3、chunk=17；
时间 Mamba 保留 state=256、expand=2、headdim=128、conv=5、chunk=243。
因此空间 Mamba 为 4 个头，时间 Mamba 为 2 个头；与注意力的 8 个头是不同概念。

## 明确保留的作者行为

- SSI 保留 ga、softmax、原始 einsum 特征聚合；adj 仍定义但未参与有效前向。
  没有按论文重新实现隐藏状态融合，也没有修改可疑的 einsum 索引含义。
- MSM 保留 kernel=2、padding=same 的 dt 卷积；原始线性投影中的 dt0 仍未使用。
- 保留作者单向扫描。same 卷积和后续时间注意力会使用未来帧，因此整个模型不能称为严格因果模型。
- 不添加位置编码、Mamba 外层归一化或新的双向融合。
- 保留作者未调用的 pre_logits、ts_attn、tokenconvmix、sep2_t、adj。
- 两个 Mamba 文件还包含语言模型、缓存和 step 辅助代码；姿态训练只调用完整序列 forward。
  本次没有验证这些非姿态入口。

上述源码与论文描述的差异仍存在，本分支优先遵循用户要求的作者源码。

## 训练与数据配置

| 设置 | 本次值 | 来源 |
|---|---|---|
| epochs / batch_size | 120 / 32 | 原始 MB_train_h36m.yaml |
| learning_rate / lr_decay | 0.0002 / 0.99 | 原始 MotionBERT |
| AdamW weight_decay | 0.01 | 原始 MotionBERT |
| MLP ratio | 2 | 原始 MotionBERT，未用作者构造函数默认的 4 |
| checkpoint_frequency | 30 | 原始 MotionBERT |
| 损失 | MPJPE + 0.5 × N-MPJPE + 20 × velocity | 原始 MotionBERT，无新增关节权重 |
| 其他辅助损失权重 | 全部 0 | 原始 MotionBERT |
| 输入与切片 | 243 帧、17 关节、xy+confidence、stride=81 | 原始 MotionBERT H36M-SH |
| rootrel / flip | True / True | 原始 MotionBERT |
| gt_2d / no_conf / noise | False / False / False | 原始 MotionBERT |

按照用户要求，这里没有采用论文的 80 epochs、batch 8、lr=5e-5。
训练器中 SAMA_Author 走原始 MotionBERT 损失路径；旧重构的加权损失分支只对 backbone=SAMA 生效。
已有本地处理数据可继续使用，未重建用户数据；本环境无法核验用户本地文件内容。

## 参数量与验证口径

完整模型总参数 **3,516,307（3.516M）**。论文 Base 表中为 **3.3M**，
按该四舍五入值计算相差约 **6.6%**，没有完全对齐。
一次完整前后向中，没有梯度的整块参数共 **78,802**，
有梯度张量包含 **3,437,505** 个参数。
后者不是严格有效参数数目：例如未使用 dt0 对应的投影行位于同一个有梯度张量中。
不能把去除无梯度张量后的数字当作论文的统计口径。
本文不声称已经匹配论文 11.7G MACs，也不以普通线性层 profiler 数字冒充 SSD 总计算量。

已验证 CPU、float32、batch=1、T=243 的输出形状、有限损失、有限梯度、
AdamW 参数更新与更新后评估输出；两个 Mamba 文件的 forward/ssd AST
与原始源码一致，Attention、Block 类也保持一致。
合成 H36M 集成检查覆盖训练、翻转评估、best/latest checkpoint 保存、显式续训、单独评估。
合成指标不是论文结果。尚未验证用户 GPU 的 batch=32 显存需求或完整数据收敛精度。

## 本地运行

```bash
git fetch origin
git switch --track origin/sama-author-baseline

python tools/check_sama_author.py --device cuda \
  --sample data/motion3d/MB3D_f243s81/H36M-SH/train/00000000.pkl

python train.py --config configs/pose3d/SAMA-author-h36m.yaml \
  --checkpoint checkpoint/sama_author_base_run1 --num-workers 4
```

若本地已有该分支，改用 git switch sama-author-baseline，然后 git pull --ff-only。
依赖沿用仓库 requirements-sama.txt。检查脚本 PASS 后再开始长训练。
如果 batch=32 超出显存，在复制的实验 YAML 中显式降低 batch_size 并记录，
这会偏离上述 MotionBERT batch 配置；本次不自动调整，也未默认添加激活重计算。

继续本次实验：

```bash
python train.py --config configs/pose3d/SAMA-author-h36m.yaml \
  --checkpoint checkpoint/sama_author_base_run1 \
  --resume checkpoint/sama_author_base_run1/latest_epoch.bin --num-workers 4
```

不要加载旧重构或 Large checkpoint；请为本次 Base 新开训练。
本次保留原训练器已有的 best score、no_eval、零 worker 和 writer 关闭修复；
没有新增 RNG/DataLoader 状态保存，因此断点续训不保证与一口气训练逐步相同。
