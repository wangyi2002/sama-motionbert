# SAMA / MotionBERT 复现接入与修改技术文档

日期：2026-09-05。仓库：`wangyi2002/sama-motionbert`，目标分支：`main`。
审查起点：`c0c65d72d5178dfa922b3d4eefaa2e82a9b3702d`（`recode`）。

## 1. 交付范围与结论

本次完成 H36M、SH 输入、T=243 的 SAMA 工程接入：模型选择、SSI/MSM、作者的注意力模块、S/B/L 配置、论文三项损失、数据处理兼容及训练/评估/checkpoint 验证。原始三个作者文件保持原样，新增可维护实现并通过 `SAMA-FIX` 或公式注释说明变化。

这是**按已公开公式和提供的作者代码重建的可运行复现候选**，不是经过 80 轮真实 H36M 训练并证实达到论文数值的官方等价实现。以下差距没有隐瞒或通过人为补参数解决：

- K/D 可从补充材料确认，但 MLP 扩张比、部分训练设置及准确的关节权重没有完整公布。
- 默认 L 实测 **16,483,147** 参数，不是论文正文的 17.3M。
- 作者空间源码没有完整实现正文 Eq.6，并包含聚合轴错误；本实现默认按公式重建。
- 当前环境完成 CPU 数值和流程验证，没有 CUDA 设备、真实 H36M 数据及作者权重；未验证 GPU batch=8 显存、速度、80 轮收敛或 P1/P2。

## 2. 依据与优先级

1. [SAMA 正文](https://openaccess.thecvf.com/content/ICCV2025/papers/Lu_A_Structure-aware_and_Motion-adaptive_Framework_for_3D_Human_Pose_Estimation_ICCV_2025_paper.pdf)：Sec.3.2–3.6、Sec.4.1、Table 1。
2. [官方补充材料](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Lu_A_Structure-aware_and_ICCV_2025_supplemental.pdf)：Table 1/2/4 与 B.1/B.3。
3. 本仓库原始 `lib/model/DSTformer-sama.py`、`mamba2.py`、`mamba2t.py`。
4. 本仓库 MotionBERT `configs/pose3d/MB_train_h36m.yaml`、数据读取及训练代码。
5. 作者未给出的部分使用明确记录的工程选择；不能把这些选择当作论文已确认设置。

补充材料存在数字不一致：S 在不同表中出现 1.1M/1.2M/1.3M，L 出现 17.1M/17.3M；K/D 则一致。本文以正文 Table 1 的参数为对照值，不推断这种差异的确切原因。

## 3. 配置对应关系

| 设置 | S | B | L | 依据 |
| --- | --- | --- | --- | --- |
| K，即 SSI/MSM 对数及 ST attention block 数 | 2 | 6 | 8 | 补充材料 |
| 特征宽度 D | 128 | 128 | 256 | 补充材料 |
| 输入帧数 | 243 | 243 | 243 | 正文 |
| 输入关节数 | 17 | 17 | 17 | H36M/作者源码 |
| 输入通道 | 3 | 3 | 3 | 作者 dim_in=3，SH 的 xy+confidence |
| 注意力头数 | 8 | 8 | 8 | 作者默认，未见型号专用设置 |
| MLP ratio | 2 | 2 | 2 | 上传的 MotionBERT 训练 YAML；作者构造函数默认是 4，存在歧义 |
| SSI state / expand / headdim / conv | 128 / 2 / 64 / 3 | 同左 | 同左 | 作者 mamba2.py 默认 |
| MSM state / expand / headdim / conv | 256 / 2 / 128 / 5 | 同左 | 同左 | 作者 mamba2t.py 默认 |

所有配置：80 epochs，batch_size=8，AdamW，初始 lr=5e-5，每轮乘 0.99，velocity 系数 20，normalized MPJPE 系数 0.5。这些值来自正文。

weight_decay=0.01、rootrel=True、翻转增强及翻转测试沿用 MotionBERT 工程。SH 输入，不启用 GT 2D、合成噪声、遮挡或 2D 预训练。`finetune=False`，从头训练，不加载 MotionBERT 预训练权重；“基座是 MotionBERT”本身不能证明需要预训练。

论文用二维坐标记号描述输入，而作者入口默认三通道。本候选沿用作者的 xy+confidence；改变 `no_conf` 会改变输入层，必须重新训练。

## 4. 原始代码审查发现

| 文件/位置 | 原问题 | 处理 |
| --- | --- | --- |
| learning.py/load_backbone | 默认实例化 MotionBERT，放入 SAMA 文件不会自动接通 | 增加明确的 `backbone: SAMA` 分支 |
| DSTformer-sama.py/import | 引用不存在的 `mamba2_minimal` 包 | 新实现使用仓库内模块 |
| DSTformer-sama.py/构造和 forward | depth=8、d_model=256、243帧及8头多处写死 | 配置化，按实际 batch/frame/head reshape |
| 回归头 | forward 跳过 pre_logits，head 却按 dim_rep 构建 | 使用实际 dim_feat→3 回归头 |
| SSM 初始化 | dt_bias/A_log/D 为 torch.empty，未赋有效初值 | 明确初始化 dt、A、D |
| segsum | mask 创建后强制 `.cuda()` | 跟随输入 device |
| mamba2t.py/motion conv | out_channels=4 写死，仅特定宽度成立 | 根据 inner/headdim 生成 nheads |
| MSM dt padding | kernel=2 的 same padding 与正文左侧零补帧不同 | 改为左补一帧，再做 kernel=2 卷积 |
| 时间 SSD | 长度必须整除 chunk_size | 仅内部右侧补零，输出裁回有效长度 |
| 空间 einsum | 混用了 chunk 和 joint 索引；单chunk情况下可能广播而不报错 | 明确使用 `ij,bjhp->bihp` 关节聚合 |
| 空间 adj | 原 adj 未实际参与前向，ga 初始全零 | 默认使用物理图归一化初始化，并实现 feature/state 双融合 |
| 无效参数 | pre_logits、tokenconvmix、ts_attn、sep2_t 等不参与当前路径 | 新模型不实例化这些无效模块 |
| 时间 in_proj | dt0 被切出后丢弃 | 移除无梯度的输出行；dt 完全由运动卷积生成 |
| checkpoint | min_loss 保存 NumPy scalar，新版安全加载失败 | 转为 Python float |
| latest checkpoint | 更新 best 前保存，min_loss 落后一轮 | 先更新 best，再保存 latest |
| no_eval | e1 未定义仍用于 best 判断 | 仅评估后执行 best 判断 |
| 数据 worker | 固定12，workers=0 仍带 prefetch 参数 | `--num-workers` 可配置，0时移除 worker 专用项 |

原文件还包含语言模型生成与单步缓存接口。这些不是姿态训练入口，新 pose-only 模块不暴露它们，避免误用不等价的单步空间推理。

## 5. 新模型的计算路径

输入 `[B,T,17,3]` → Linear(3,D) → K 次「SSI空间残差 + MSM时间残差」→ K 个「空间Attention+MLP、时间Attention+MLP」block → LayerNorm → Linear(D,3)。

SSI 输入 reshape 为 `[B*T,17,D]`，MSM 输入为 `[B*17,T,D]`。所有中间 reshape 都来自当前 batch 的维度；最终输出 `[B,T,17,3]`，预测全部帧。没有新增位置编码，没有新增双向时间扫描。

注意力沿用作者版本的 V 分支 `(5,3)` depthwise Conv2d。因此整网并非严格因果模型；MSM 的单向递推不能等同于在线预测。注意力块内仍保留作者的归一化和残差次序，没有混入用户 mamba2 分支的 TemporalGCN。

### 5.1 SSI 按论文公式重建

物理图使用 H36M 的17关节边并添加自环，计算 D^(-1/2)(A+I)D^(-1/2)，作为可学习 logits 初值。每次 forward 对行作 softmax 得到 M。论文对“归一化后直接学习 M”还是“学习 logits 后持续 softmax”没有完全澄清；这里采用后者，属于记录在案的实现选择。

默认 `ssi_mode: paper`：

1. x'_i = x_i + Σ_j M_ij x_j；在乘每个位置自己的 dt **之前**进行融合。
2. h_i = exp(A*dt_i) h_(i-1) + dt_i B_i x'_i。
3. H_i = h_i + Σ_j M_ij h_j。
4. y_i = C_i H_i，再保留作者的 D skip、SiLU门控、RMSNorm及输出投影。

实现不显式保留全部 `[B*T,J,H,P,N]` 状态，而利用 scalar-A 的 SSD 转移矩阵 L，将状态融合写成 `(I+M)L`，再与 `C_i·B_s` 及输入收缩。独立测试显式构造隐藏状态，验证输出及 adjacency/dt 梯度一致。

`ssi_mode: author_feature` 是另一个明确命名的对照：保留原始源码“对 dt*x 做 softmax(ga) 特征融合”的思路，并修正关节轴；不实现 Eq.6。它不是原始错误代码的逐位复刻，也不能标注为论文完整 SSI。

### 5.2 MSM 与 SSD

MSM dt 由左补零后的 kernel=2 Conv1d 学习，输入为相邻时间特征 `[u_(t-1),u_t]`，输出 head 数自动随宽度变化。使用 softplus(dt + dt_bias) 保证正时间步长。

状态初始化参考有效的 Mamba2 初始化方式：dt 在 [0.001,0.1] 对数均匀采样后做 softplus 逆变换；A_log 为 [1,16] 均匀随机值的对数；D=1。这保证参数有定义，但不能证明与作者实际训练初始化一致。

时间 SSD chunk 默认64。243内部补至256，但只返回前243帧。补零点在有效序列之后，单向递推不会反向影响有效输出。chunk=1/4/13/64 与独立逐步递推的输出和输入梯度均通过测试。更换 chunk 会改变浮点累加顺序和实现开销，不应当宣称 MAC/速度与作者243整块实现完全相同。

### 5.3 损失

`L = mean_j,t(w_j * ||pred-gt||_2) + 20 * MPJVE + 0.5 * N-MPJPE`。

本次未在正文/补充材料中找到准确17关节权重，也没有作者训练脚本提供这些值。配置用17个1作为**显式占位**，此时第一项退化为普通 MPJPE。不能把它称为已完整对齐的非均匀 weighted MPJPE。

权重应为17个有限正数；不自动除以权重和，以免暗中改变各损失的相对比例。拿到作者权重后需同时核对其归约方式。SAMA路径只计算这三项，其他四项辅助损失系数必须为0。

## 6. 参数量与 MAC 的处理

直接对实际模型所有参数求 numel，全部参数在反传检查中都有梯度；不存在为了匹配表格而添加的无效参数。

| 型号 | K/D | 默认ratio=2实测参数 | 改ratio=4的诊断统计 | 正文参数 |
| --- | --- | ---: | ---: | ---: |
| S | 2/128 | 1,146,093 | 1,409,261 | 约1.1M |
| B | 6/128 | 3,435,969 | 4,225,473 | 约3.3M |
| L | 8/256 | 16,483,147 | 20,685,643 | 约17.3M |

ratio=2 是上传 MotionBERT YAML 的实际值；ratio=4 是作者构造函数默认值。两者都不能让所有型号同时对齐论文，故未以参数量反推并擅自声明“正确 ratio”。L 默认少于17.3M约0.817M，约4.7%。

差异可能涉及作者未提供的型号专用 state/expand/head/MLP 设置、回归表示层、无效模块是否被计数、未公开修改或论文表格版本差异。当前证据不能唯一定位。

本次没有将普通 profiler 的结果当成完整 SSD MAC，也没有宣称本实现是53.2G。新的SSI公式路径、去除的无效模块、时间chunk及einsum收缩次序都影响计数口径。需在型号最终对齐后分别报告 Linear/Conv/Attention MAC、SSI/SSD 数学MAC和实测延迟/显存。`tools/check_sama.py` 只报告准确参数量，不输出可能误导的总MAC。

## 7. 数据准备与本地运行

以下命令均在仓库根目录执行。Python建议3.10或以上；按本地驱动安装适合的 PyTorch CUDA wheel，再安装 pose-only 依赖。本实现不依赖 `mamba_ssm`、`causal_conv1d` 或 Triton 扩展；因此不能把官方融合内核的性能预期直接套用到这里。

```bash
git pull --ff-only origin main
python -m pip install -r requirements-sama.txt
python tools/test_sama_math.py
python tools/check_sama.py --config configs/pose3d/SAMA-large-h36m.yaml --device cuda
```

没有CUDA时将最后一个命令的device改为cpu。验证默认batch=1，包括243帧前向、Eq.8损失、反向、梯度有限性与一次AdamW更新。它不是正式训练结果。

把解压后的 `h36m_sh_conf_cam_source_final.pkl` 放在 `data/motion3d/`，然后：

```bash
python tools/convert_h36m.py
```

原转换脚本固定243帧，训练步长81，测试步长243，生成 `data/motion3d/MB3D_f243s81/H36M-SH/train/` 和 `test/`。保留原来的关节次序、图像宽高归一化和3D标签尺度。数据文件中同时有2D检测、confidence、3D标签、相机及动作/序列信息，并非只有2D关节。

训练Dataset读取切片中的 `data_input`/`data_label`；评估额外读取原始PKL的split/source/action、2.5d_factor及joints_2.5d_image。仅复制切片但缺少原始PKL仍无法完成评估。

若沿用MotionAGFormer的切片，必须核对切片索引、排序、步长、归一化和测试补帧行为与本仓库一致。正式复现更稳妥的起点是用同一原始PKL运行本仓库转换脚本。不要将不同切片版本混入同一目录。

真实片段检查示例：

```bash
python tools/check_sama.py --config configs/pose3d/SAMA-large-h36m.yaml --device cuda --sample data/motion3d/MB3D_f243s81/H36M-SH/train/00000000.pkl
```

正式训练与评估：

```bash
python train.py --config configs/pose3d/SAMA-large-h36m.yaml --checkpoint checkpoint/sama_l_243_run1 --num-workers 4 --seed 0
python train.py --config configs/pose3d/SAMA-large-h36m.yaml --checkpoint checkpoint/sama_l_243_run1 --resume checkpoint/sama_l_243_run1/latest_epoch.bin --num-workers 4
python train.py --config configs/pose3d/SAMA-large-h36m.yaml --checkpoint checkpoint/sama_l_243_eval --evaluate checkpoint/sama_l_243_run1/best_epoch.bin --num-workers 4
```

S/B只需换对应YAML及独立checkpoint目录。SAMA取消隐式自动恢复，需明确传入 `--resume`；新实验务必使用新目录。checkpoint仍使用MotionBERT键名 `model_pos`，与用户motionformer中的checkpoint不互通。

checkpoint恢复epoch/lr/optimizer/model/best值，但本次未扩展成保存所有随机状态的严格逐位续训。也未加入CPU与DataParallel之间的键名自动转换；跨设备加载需匹配保存时的包装方式。

默认开启逐块activation checkpoint以降低训练激活显存，通过重算交换运行时间；没有改变参数数量。GPU batch=8尚未实测；先用batch=1检查，再测试目标batch。若降低batch完成训练，应将其记为不同训练设置。

351帧需要另行生成351切片、调整clip_len/maxlen/data_stride/data_root并验证评估索引。模型reshape/SSD已支持非固定243长度，但本交付的正式数据配置和转换命令仅覆盖243帧。

## 8. 验证记录与边界

验证环境：Python3.12，PyTorch2.14.0+cpu，einops0.8.2，NumPy2.3.5，SciPy1.17.0；无CUDA设备。这里是测试环境记录，不是论文环境要求。

| 检查 | 结果与含义 |
| --- | --- |
| `tools/test_sama_math.py` | 时间SSD与独立递推在4种chunk下一致；SSI与显式隐藏状态融合输出/梯度一致；均匀weighted loss校验通过 |
| L默认配置，B=1,T=243 | 前向、损失、全部参数梯度和AdamW更新通过；参数16,483,147 |
| B默认配置，B=1,T=243 | 同上；参数3,435,969 |
| `tools/test_sama_training.py` | H36M格式合成数据经过真实DataReader、切片、Dataset、训练、翻转评估、best/latest保存、续训及单独评估流程 |
| 短序列维度检查 | T=9模型前反传通过，避免遗漏作者243写死的reshape |
| 静态检查 | Python编译及git diff空白检查 |

合成数据测试使用的是正式模型与训练函数，但样本不是真实H36M。合成P1/P2只是流程诊断，不能引用为复现精度。未完成80轮训练，不承诺正文L的36.9/31.3，也未复现GT2D的11.9。

本地可重复运行：

```bash
python tools/test_sama_math.py
python tools/test_sama_training.py
```

第二个脚本只在自动清理的临时目录生成少量合成数据，不会覆盖用户数据。

## 9. 文件修改清单

| 文件 | 用途 |
| --- | --- |
| lib/model/SAMA.py | 配置化整体架构、残差/reshape、回归头、activation checkpoint |
| lib/model/sama_ssm.py | pose-only SSI/MSM、有效初始化、设备安全、chunk SSD、论文/作者特征对照模式 |
| lib/model/sama_blocks.py | 从作者文件提取attention/MLP，修正243/8写死，删除未调用sep2_t |
| lib/model/sama_loss.py | 显式weighted MPJPE及Eq.8组合 |
| lib/utils/learning.py | SAMA模型加载入口 |
| train.py | SAMA损失、worker参数、配置检查、恢复策略、best/latest与标量兼容 |
| configs/pose3d/SAMA-{small,base,large}-h36m.yaml | 三型号、每项设置的来源与未确认项注释 |
| requirements-sama.txt | 姿态估计最小依赖 |
| tools/check_sama.py | 合成/真实片段形状、参数、前反传和更新检查 |
| tools/test_sama_math.py | 独立递推正确性测试 |
| tools/test_sama_training.py | 数据与训练评估恢复流程集成测试 |
| README.md | SAMA入口及本技术文档链接 |

原始三个作者文件未覆盖；不直接训练 `DSTformer-sama.py`。通过明确配置 `backbone: SAMA` 使用本次实现。若要重新审查作者实验版本，可对比审查起点提交。

## 10. 下一步确认项

在投入完整L训练前，优先向作者确认以下内容（本次没有代用户发送任何消息）：

1. T=243的S/B/L完整训练YAML，特别是MLP ratio、空间/时间state、expand、head、回归头与17.3M的统计脚本。
2. weighted MPJPE 的17个权重、关节顺序及归约方式。
3. SSI实际训练使用了Eq.6隐藏状态融合，还是提供文件中的feature-only实验版本；正确einsum应为何式。
4. MSM相邻帧使用左侧补零还是源码same padding；A/dt/D初始化是否在未提供的代码中完成。
5. SH是否同一份PKL、是否含confidence、数据切片/增强/评估协议、是否从头训练及确切依赖版本。

当前已具备开始工程试跑的条件；正式结果应标注为本仓库复现候选。收到准确配置后，先重新核对参数量和MAC口径，再开展论文数值对齐实验。
