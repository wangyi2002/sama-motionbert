# 作者 Base：显存调度与计算量审计

本次修改基于 99a7370，更新 sama-author-baseline 分支。
本说明取代旧文档中“120轮、batch32、未开启重计算”的配置说明。

## 作者代码边界

本次不修改 lib/model/sama_author 中的三个作者适配文件，也不修改原始作者文件。
此前为 Base 进行的 K=6/D=128、初始化及必要维度修复仍保留，不声称逐字等同最初附件。
新建 lib/model/sama_author_runtime.py，在继承类外层调度原有 forward。
没有更改 SSI 邻接计算、MSM 卷积、扫描、状态维度、时间分块或注意力。
权重名称和 state_dict 不变，不新增参数，旧 Base 权重可严格加载。

## 显存处理

原先一次为整个 batch 保留所有层的激活。现在：

1. runtime_microbatch=1，沿 batch 维逐条计算，每条仍包含完整 243 帧与 17 关节。
2. runtime_checkpoint=True，在每条完整作者 forward 外使用非重入激活重计算。
   正向保留输入，反向逐条重建需要的中间张量；以额外计算换取显存。
3. 拼接八条输出后，仍由原训练器计算整个 batch 的损失、反向和一次 optimizer.step。

这不是把训练 batch 改成 1，也没有把 n_mpjpe 等损失拆成八个独立优化步骤。
评估同样逐条前向，避免翻转评估一次占用整个 batch 的中间内存。
本配置 dropout 为零、没有 BatchNorm；调度应在浮点舍入误差内保持输出和梯度。
提供 tools/test_sama_author_runtime.py 比较完整 batch 与调度版的所有有效参数梯度。

预计训练峰值由一条样本的计算图主导，加上完整 batch 输出、权重和优化器状态。
不能保证恢复到恰好 4GB：作者使用完整 243 帧 SSD，其单条运算临时张量仍存在。
当前环境只有 CPU，不能声称已在用户 16GB GPU 上验证，也不能保证绝不 OOM。
本地短测通过后再长训；不要关闭重计算或提高 runtime_microbatch 后沿用短测结论。
单条也超限时，需要另一轮实测定位，不能靠静默缩短序列或漏算运算量解决。

## 训练超参数

已直接更新配置：epochs=80、batch_size=8、learning_rate=0.00005、lr_decay=0.99。
保持 Base K=6、D=128、T=243，AdamW，velocity=20、scale=0.5。
论文未明确的 weight_decay=0.01 等沿用原设置。

## 参数量和计算量

总参数仍为 3,516,307，对照论文 Base 的四舍五入值 3.3M 高约 6.6%。
没有删除作者未使用参数来凑数字。

tools/profile_sama_author.py 在 batch=1、T=243、eval/no_grad 下统计：

- aten::mm、aten::bmm、aten::addmm 的 FLOPs/2；
- 实际执行的 Conv1d/Conv2d 输出元素数 × 每输出的核乘加数；
- 不重复叠加线性层 hook，也不重复计入 profiler 的卷积；
- 作者纯 PyTorch SSD 中 einsum 降为矩阵乘法，因此包含在统计内；
- 不包含偏置加法、归一化、softmax、exp、激活和其他逐元素操作。

这是明确口径的“执行矩阵/卷积 MACs”，不是全部标量 FLOPs。
报告每片段和每帧两种单位。训练重计算的额外工作不计入推理 MACs。
不同 einsum contraction 路径或后端实现可能改变实际执行计数。

CPU PyTorch 2.14 / float32 实测为 **24,170,732,544 MACs/片段（24.171G）**，
即 **99.468M MACs/帧**；其中矩阵乘法 23.924G，卷积 0.247G。
该口径约为论文 11.7G 的 2.07 倍，不能同时承诺
“作者计算不变”和“实际计算量一定接近论文”。要追平数字，需要作者准确的 Base 实现、
配置和统计口径，或获得允许后改变计算实现；本次不冒充已经对齐。

## 本地验证与运行

```bash
git pull --ff-only
python tools/profile_sama_author.py --device cuda --train-batch 8
python train.py --config configs/pose3d/SAMA-author-h36m.yaml \
  --checkpoint checkpoint/sama_author_base_memory_run1 --num-workers 4
```

profile 脚本先审计一条片段，再进行完整 batch8 的损失、反向、AdamW 更新。
输出 peak_allocated_GiB、peak_reserved_GiB，是本进程的 PyTorch 峰值，不包括其他 GPU 进程。
因此可用于验证本机显存，不能把 CPU PASS 当作 GPU 显存结论。

本次 CPU 验证结果：batch8、243帧完整更新 PASS；
batch2 原批量前向与逐条重计算的输出及全部有效参数梯度一致性检查 PASS。
后者使用 float32 容差（输出 atol=2e-5/rtol=2e-4，梯度 atol=2e-4/rtol=2e-3）。

若本地配置已有未提交修改，先保留这些修改，再合并更新；不要用强制重置覆盖实验设置。
