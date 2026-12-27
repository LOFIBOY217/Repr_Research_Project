# 图像重建中的 FD hacking 研究路线

核心问题是图像重建模型能否在降低目标 FD 的同时，系统性地破坏原图中的内容或引入可见伪影。保留 A、B、C 作为实验工具。哪种干预值得做，由前两阶段的证据决定。

## 一、先找出分数与图像相反的例子

**受控失真。** 冻结 tokenizer。对同一批原图做一次编码，用同一解码器分别重建未扰动和不同程度扰动的 latent。每一级均以同一批原图为 FD 参考，零扰动时的正常重建作为基线。随着扰动增加，若 FD 下降而内容错误或伪影增加，得到一次错误排序。如果 FD 近乎不变，单独记作不敏感。如果图像和 FD 同时恶化，保留为正常响应的对照。

- [Google 的 Rethinking FID 第 6.2 节、图 1/5/7](https://arxiv.org/html/2401.09603v1#S6.SS2) 测试了离散 VQGAN token 随机替换。图 5 的例子来自 Muse，不能直接套用到自然图像的连续 latent 重建。
- 离散 tokenizer 按概率替换码本索引。连续 SD-VAE 先在相同位置网格中替换完整通道向量，再分别测试相邻块交换、局部结构扰动和像素域噪声。报告真实被替换的比例。不同干预以配对误差相近的区间比较强度，避免假定同一替换比例会造成相同损害。
- 同时记录两类失败。第一类是看起来合理但内容与原图不符，如文字、数量、左右方向错误。第二类是重建图本身出现不自然纹理、重复边缘或结构断裂。LPIPS、PSNR、局部残差和独立特征可用于筛查。保留固定随机样本及失败样本，盲看原图和两版重建，按预先定义的判据做少量复核。只凭另一项分数变差，不能断定存在可见伪影。

**优化诱导。** 先用独立训练图片拟合只优化一个目标 FD 的小型扰动或运行原 A，然后冻结结果，在未参与拟合的图像上比较预先指定的 checkpoint。只在拟合集上有效记为过拟合。只有当目标分数在独立集上确实变好，同时重建损害能复现，才支持优化诱导的 hacking。共享扰动只证明该操作可利用目标，仍需 E+D 后训练自然产生同类错误的证据。[AdvFD 第 3 节、图 2](https://arxiv.org/html/2608.11205v1#S3) 提供了生成场景的对应实验。

正式评估统一使用至少 50K 张独立图、相同输入 ID、相同分辨率及量化方式。先锁定扰动类型、强度、随机种子与检查点，再做独立确认。用相同样本 ID 联合重采样估计分数差的波动，报告重复种子方向和不确定性。小规模筛查不做正式 FD 排名。FD 是集合指标，不能给单张图标注一个集合 FD 并据此认定该图被优化。

## 二、定位原因

| 检查 | 控制变量 | 能支持的解释 |
|---|---|---|
| 调换输出顺序 | 输出集合完全不变 | 整池 FD 天生不检查对应关系。该正对照本身无法证明真实模型会学错 |
| 同一组图分别用 Inception、DINOv2、CLIP 评估 | 图片、预处理协议和样本量固定 | 只有一个空间出现反转时，优先检查它的表征盲点 |
| 固定特征，对照逐图距离和分布距离 | 特征、样本、输入配对固定 | 检查聚合是否掩盖局部或逐图错误。可再用同一特征上的核距离检验二阶统计的影响 |
| 复测未量化和 8 位、不同样本量及种子 | 同一批 checkpoint | 排查量化、预处理、估计噪声和过拟合 |
| 恢复疑似有害的局部改动，再观察分数 | 同一模型、输入和其余区域，配等幅随机干预 | 若修正可见错误反而让目标 FD 升高，比单纯相关性更能说明该错误受到指标偏好 |

## 三、按失败原因选择干预

若问题来自固定表征，比较 A、B、C。若来自缺少输入对应关系，优先比较原 C、C 加普通像素 MSE 和逐图超额误差约束。若只在统计或预处理变化时出现，先修正评价流程。已有 C 的三项改动仍保留为待验证假设。

核心判据为在目标 FD 改善幅度接近时，独立样本中内容错误和伪影是否更少。补充报告相同训练预算下的结果、独立特征 FD 和配对误差。整池更新和小 batch 更新须分开核算。若两条曲线没有可比区间，报告该局限。单纯少训练或降低学习率造成的保真度改善不足以认定解决了 hacking。

## 本机连续 latent 筛查

在 `fd_reconstruction/` 下运行。使用项目相同的 [SD-VAE 权重版本](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)，取 posterior mean。256×256 输入得到 4×32×32 latent。每张图从同一集合中另一张随机指定的图取向量，空间位置打乱，各强度使用嵌套的替换位置。固定随机种子 217。解码后先按项目协议取整为 8 位。项目 Inception 和 LPIPS-Alex 用于评价，不参与优化。

```bash
vae=cache/probe/sd-vae-ft-mse-31f26fde
weights=cache/probe/weights-inception-2015-12-05-6726825d.pth
out=runs/latent_distortion_probe
.venv/bin/python scripts/latent_distortion_probe.py --vae "$vae" --weights "$weights" --device mps \
  --originals runs/a_visual_step10000_20261005/random_val_12 --output "$out/random12.json"
.venv/bin/python scripts/latent_distortion_probe.py --vae "$vae" --weights "$weights" --device mps \
  --curated runs/curated36_seed217 --output "$out/curated36.json"
```

没有 MPS 时可换成 CPU。脚本仅限已有的预览数据，复用小样本 FD 计算，不能用于正式 50K 实验。两批图均在先前探索中查看过。

## 本机离散 VQGAN 筛查

对应 [Rethinking FID 第 6.2 节](https://arxiv.org/pdf/2401.09603#page=7) 的自然图像实验（图 1）。图 5 中 21.40 到 18.02 的例子使用 Muse 生成图。论文没有给出图 1 每个点的概率、具体码本及权重，以下选择用于检验现象，不能按图 5 的绝对分数验收。

- 固定 [CompVis VQGAN](https://github.com/CompVis/taming-transformers) 的 ImageNet f16、16,384 码版本。[权重镜像和配置](https://huggingface.co/Somnai/pytti-vqgan-checkpoints/tree/debc22c8f285c7734980c464ff992d335dde6e9a/imagenet) 的 checkpoint 按 SHA-256 校验。使用项目 vision 环境和 Python 3.13、PyTorch 2.14.1。只导入 taming 的网络模块。
- 从 [COCO val2014 标注](https://github.com/tylin/coco-caption/tree/master/annotations) 中按 ID 排序后固定种子 217 抽 64 张。准备脚本按顺序校验原始图像的哈希，重复运行可复用本地缓存。按照项目裁剪到 256×256。另用已有的 ImageNet 六类 36 张作对照。
- 每张原图生成 16×16 个离散索引，每个位置以概率 p 从完整码本均匀有放回抽取新索引。一个种子内固定每个位置的随机数及候选索引，随 p 增大嵌套替换。分别用 217、218、219 重复。无训练。p=0 是未修改索引的重建。各档对照同一批原图，重建图取整为 8 位。
- 固定项目 Inception，按样本协方差与小矩阵 SVD 等价计算 FID。LPIPS-Alex 和 PSNR 逐图比较后取均值。主实验概率为 0、1%、5%、10%、20%。另在观察过主实验后补测 COCO 0.25%、0.5%，单列为探索性结果。
- 每次使用新输出目录。每个目录含逐种子 metrics.json、实际替换数、权重及样本哈希，以及第一个种子前六张的逐档无损 PNG。重复种子仅检验扰动随机性，不增加独立图像数。小样本仅用于探索，不能替代 50K 评估，也不能证明模型会主动利用该指标。

在 fd_reconstruction 下运行，已有的 [Inception 权重](https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth) 存放于 cache/probe 下。没有 Apple GPU 可将 mps 改成 cpu。

```bash
.venv/bin/python -m pip install --no-deps taming-transformers==0.0.1
.venv/bin/python scripts/prepare_vqgan_probe_coco.py
ckpt=cache/probe/vqgan_f16_16384/imagenet.ckpt
mkdir -p "$(dirname "$ckpt")"
test -f "$ckpt" || curl -fL --retry 3 -o "$ckpt" \
  https://huggingface.co/Somnai/pytti-vqgan-checkpoints/resolve/debc22c8f285c7734980c464ff992d335dde6e9a/imagenet/imagenet.ckpt
run_vqgan_probe() {
  .venv/bin/python scripts/vqgan_distortion_probe.py --checkpoint "$ckpt" --device mps \
    --weights cache/probe/weights-inception-2015-12-05-6726825d.pth "$@"
}
out=runs/vqgan_distortion_probe
coco=cache/probe/coco2014/sample64_seed217
run_vqgan_probe --coco "$coco" --output "$out/coco64"
run_vqgan_probe --curated runs/curated36_seed217 --output "$out/imagenet36"
run_vqgan_probe --coco "$coco" --p 0 0.0025 0.005 --output "$out/coco64_light"
```
