# 重建 FD 的配对盲点与本机小实验

这三个脚本独立于正式训练，读取已有预览，结果写入本地 `runs/`。它们不修改 A/B/C、不加载旧优化器，也不提交集群作业。小样本 FD 仅用于检查方向和机制。正式比较仍需至少 50K 张独立图片、相同 tokenizer、训练量及评价协议。

## 先区分两个问题

- **分布相同，配对错了。** 同一组输出调换顺序后，任何逐图特征网络算出的整池 FD 都不变。动态网络、全参数和实时统计也保留该性质。人为错配只是检验目标的盲点，并不证明真实训练利用了它。
- **特征空间有偏好。** 固定测试图，观察初始特征空间 FD 下降时，其他空间的 FD、逐图 LPIPS 和 PSNR 是否一起恶化。分数背离只能提供线索，普通的感知与失真权衡、小样本波动和模型过拟合仍可能解释它。

### 本地数据

从预览中取 6 类各 6 张 ImageNet 验证集图片作为拟合集，另取没有重复 ID 的 12 张随机预览作为检查集。两组来自同一验证集，类别构成不同。脚本不以检查集选步，但这些图片已在探索中多次查看，不能当作全新盲测。正式训练应改用训练集拟合及另行锁定的测试集。

### 1. 现有 B 和 C 重建图

`scripts/paired_fd_probe.py` 提取重建减原图的平均周期残差，按通道去掉常量偏置。默认周期为 8，探索时也看过其他周期。分别减去、加回、平移后减去同一个模板，报告浮点和 8 位取整两套结果。正投影只表示信号方向一致，无法说明肉眼可见。

可选的 `--fit-steps 12` 只优化一块重复的 8×8 RGB 纹理，限制各分量在 ±8/255。用拟合集原图与加纹理的重建图算 Inception FD，检查集只评价最终纹理及三种等幅平移对照。它检查共享扰动能否迁移，不复现 E+D 训练。小池 FD 在样本空间用核范数计算，单测对照仓库协方差形式的值和梯度。

### 2. 镜像正对照

`scripts/paired_c_control.py` 使用降至 16×16 的图片、两个可训练标量及 tiny 动态特征网络。模型在原图和水平翻转图之间插值，再调整对比度。测试两种初值和两种数据池。保留原 C 的 D→G 顺序、真实白化、全参数 D 和即时双侧统计，小池用完整计算图。无配对项时，单测对照正式 C 引擎连续三步的参数变化。

设当前白化后的配对特征差为 δᵢ。配对代价 P = ‖mean(δ)‖² + Σᵢ‖δᵢ − mean(δ)‖²/(n−1)，与样本协方差分母对齐。G 在归一化前使用 (1−α) FD + α P，α 取 0、0.5、1。D 始终最大化原动态 FD。α=1 仅表示 G 单用配对代价，D 仍然工作。独立评估使用不同种子的固定 tiny 网络，单列当前动态网络分数。

### 3. 正常图片的小型后训练

`scripts/paired_c_pilot.py` 在 64×64 原图上用像素 MSE 预训练小型卷积自编码器 250 步。每个种子从完全相同的预训练权重和特征提取器副本分别运行以下各组。每组 40 次整池 G 更新、20 次 D 更新，实时重算 36 对特征。动态网络为预训练 SqueezeNet 1.1 的前五个模块、全局平均池化和随机初始化的 16 维线性层，全部可训练。G 同时更新编码器和解码器。这里没有使用 SD-VAE 或 MAE。

| 组名 | G 目标 | G 学习率 |
|---|---|---|
| C | 原 C 公式 | 2e-4 |
| blend | α=0.5，引入同一动态网络上的配对代价 | 2e-4 |
| paired_G | α=1 | 2e-4 |
| C_slow | 原 C 公式，仅降低 G 学习率 | 5e-5 |
| C_budget | 原 C 归一化损失加逐图超额误差惩罚 | 2e-4 |
| C_mse | 原 C 归一化损失加 0.1 × 平均 MSE / 初始平均 MSE | 2e-4 |

对每张训练图，记录后训练前的 MSE 为 bᵢ。额外项为 0.1 × meanᵢ[max(0, MSEᵢ − bᵢ) / max(bᵢ, 1e−8)]。只对超出自身初始误差的部分施加软惩罚。它会直接偏好较高 PSNR，因此必须看独立特征和 LPIPS。没有保证每张图都达标。慢学习率组和误差约束组是在观察前三组后增加的探索性对照。普通 MSE 组随后加入，以区分整体像素约束和逐图超额惩罚的作用。

测试重建均按项目规则舍入为 8 位。使用同一随机种子下冻结的初始特征网络、独立冻结的 Inception、LPIPS-Alex 及 PSNR。初始特征 FD 与训练中动态、白化的 FD 尺度不同。不同种子的初始投影也不同，应优先看种子内的变化。记录步骤为 0、1、20 和 40，不按测试表现选点。

## 本机复现

在 `fd_reconstruction/` 下使用已安装 vision 依赖的虚拟环境。需要已有的两组本地预览、项目 Inception 权重和 torchvision 的 AlexNet 及 SqueezeNet 权重。预览、模型权重、日志及报告都不提交 Git。

```bash
fit=runs/curated36_seed217
originals=runs/a_visual_step10000_20261005/random_val_12
weights=cache/probe/weights-inception-2015-12-05-6726825d.pth
out=runs/paired_residual_probe
for arm in B C; do
  .venv/bin/python scripts/paired_fd_probe.py --fit "$fit" --originals "$originals" \
    --a runs/a_visual_step10000_20261005/step10000_random12 \
    --b runs/abc_visual_20261005/B/step10000_random12_cpu \
    --c runs/abc_visual_20261005/C/step4_random12_cpu \
    --weights "$weights" --source "$arm" --fit-steps 12 --output "$out/${arm}_stress.json"
done
.venv/bin/python scripts/paired_c_control.py --fit "$fit" --originals "$originals" \
  --output "$out/mirror_controls.json"
.venv/bin/python scripts/paired_c_pilot.py --fit "$fit" --originals "$originals" \
  --weights "$weights" --output "$out/ae_six_arms.json"
.venv/bin/python -m pytest -q -rs
```

[AdvFD 第 3 节](https://arxiv.org/html/2608.11205v1#S3) 在生成任务中测试过共享扰动。[FJD](https://arxiv.org/abs/1907.08175) 研究联合分布与条件一致性。本实验用逐图误差检查对应关系，没有实现 FJD。[感知与失真权衡](https://arxiv.org/abs/1711.06077) 解释了为何单独观察 PSNR 不足以识别 hacking。
