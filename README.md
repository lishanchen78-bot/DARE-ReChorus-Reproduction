# 长序列推荐解耦嵌入（DARE, ICLR 2025）复现与改进 —— ReChorus 2.0

**复现论文**：*Long-Sequence Recommendation Models Need Decoupled Embeddings*（Ningya Feng, Junwei Pan, Jialong Wu et al., ICLR 2025）  
**实现框架**：ReChorus 2.0（`ContextSeqReader` + `CTRRunner`）  
**实验数据集**：
- **`ML_1MCTR`**（活跃 `6,033` 用户 / `3,125` 物品 / `297` 类目，`max(user_id)=6,034`；`train 983,644 / dev 5,378 / test 5,180`，**UTC 时区 + 整数 ID 排序**，时间戳单位 `1 s`，两阶段模型 `history_max=200, retrieve_k=20`）
- **`MINDCTR`**（原始 CSV 活跃 `15,335` 用户 / `2,368` 物品 / `14` 大类，`max(user_id)=15,509`、`item_meta 2,713`；`ContextReader`: `2,774,905 / 273,536 / 131,067`，`ContextSeqReader`: `2,823,164 / 276,993 / 133,027`，见第 7 节说明；时间戳单位 **`1,000 s`**，已由 `DARE.py` 的 `--time_unit_sec` 自动检测校正）  
**实验规模**：主实验与消融/效率/敏感性 **94 组**（`ML_1MCTR` 51 + `MINDCTR` 43）+ **5 个**框架内置 CTR 基线补充实验 **40 组**（DeepFM / DCNv2 / FinalMLP / ETA / SDIM）= **134 次 GPU 训练**（与序列内置基线 DIN / DIEN / CAN 合计对比 **8 个**框架内置 CTR 模型）  
**实验环境**：NVIDIA GeForce RTX 4050 Laptop GPU（驱动 616.56）/ Windows 11 / Python 3.12.8 / PyTorch 2.9.1+cu126（已验证依赖版本见第 3 节）<br>
**开源仓库**：<https://github.com/lishanchen78-bot/DARE-ReChorus-Reproduction>

<p align="center">
  <img src="code/figures/fig_arch_dare_ti.png" alt="Architecture Comparison: TWIN vs DARE vs DARE-TI" width="96%"/>
</p>

---

## 1. 核心结论速览（已包含全部 Bug 修复后的重跑结果）

1. **梯度主导与方向冲突（Finding 1）**：在 `ML_1MCTR`（`i_genre_c`）上复现出表示支路对注意力支路 **535.1×** 的行级梯度主导与 **65.63%** 负余弦方向冲突（N=59,400；原论文 Fig. 3 为 64.31%）；在 `MINDCTR`（`i_category_c`）上观测到 **908.9×** 主导与 **34.54%** 冲突（N=2,800）。
2. **DARE 解耦与 `DARE-TI` / `TWIN-TI`（修复 `MINDCTR` 1000s 时间单位后重跑）**：
   - 修复 `DARE.py` 对 `MINDCTR` 的 1000× 时间戳单位误判后，**10 组 `MINDCTR *_TI` 实验全部显著提升**：
     - `DARE-TI`（`d=16` 3-seed）：`0.6589 → 0.6642 ± 0.0056`（较 `DARE 0.6602` +4.0‰，较 `TWIN 0.6572` +7.0‰）；学出物理时间衰减率 `α = 0.587 ± 0.024`，约为电影领域 `ML_1MCTR`（`α = 0.286 ± 0.010`）的 **2.05×**。
     - `TWIN-TI`（`d=16` 3-seed / `d=64` s=0）：因将 32 桶真实物理时间间隔嵌入 $E^{\Delta t}$ **同时共享进表示空间 $E_{\text{Repr}}$**，在新闻场景（测试集 93.95% 样本 `dt=0`、时效性本身是强 CTR 特征）飙升至 **`0.6753 ± 0.0018`**（`d=16` 全场最高）与 **`0.6818`**（`d=64` 全场最高，LL `0.1481`）。
     - 非对称 `DARE (64/16)` 达到不含时间嵌入模型的高维最优 **`0.6686 AUC / 0.1481 LogLoss`**。
   - 在 `ML_1MCTR` 上，`d=16`（3-seed）`DARE`（`0.7872 ± 0.0006`）**标准差**约为 `TWIN`（`0.7886 ± 0.0043`）的 **1/7**（`0.000612` vs `0.004275`，标准差比 `6.99×`，样本方差比 `48.83×`）；`d=64`（单种子 `s=0`）`DARE-TI` 达 `0.7913`（较 `TWIN 0.7786` +12.7‰）。
   - **检索阶段 NDCG@20（`d=16, s=0`）**：`ML_1MCTR` 为 `TWIN 0.2233 → DARE 0.2666 (+19.4%) → DARE-TI 0.3500 (+56.8%)`（严格排序 `TWIN w/ proj. < DIN < TWIN < TWIN-4E < DARE < DARE-TI`）；`MINDCTR` 为 `TWIN 0.2363 → DARE-TI 0.5362 (+126.9%) / DARE 0.5573 (+135.8%) / TWIN w/ proj. 0.5628 (+138.2%) / TWIN-4E 0.5786 (+144.8%)`。
3. **内置 `ETA / SDIM` 深度源码审计与退化根因定位**：
   - 修复右填充掩码反转、`SDIM`（忽略 `mask_long`、`F.embedding_bag` 误用 `cumsum` 结束偏移导致 CPU 崩溃且 CUDA 静默错位）与 `ETA`（`reuse_hash=0` 维度崩溃、`-hash_bits` 掩码泄露、桶编号差非汉明距离）后，在随库默认 `Adam + l2=1e-4` 口径下 `SDIM` 在 `ML_1MCTR` 上由 `0.5152 / 0.5123` 升至 `0.6325 ± 0.0060 / 0.6136`（`+11.74 / +10.13 pp`），但 **`ETA` 在 4 组 `ML_1MCTR` 配置上仍退化为单值常量预测（`AUC=0.5000`, `uniq=1`, 权重约 `1e-34`）**。
   - **退化根因（对照实验已证实）**：`BaseModel.init_weights` 将嵌入与 `W_q/W_k/W_v/W_o`、DNN 均初始化为 `N(0, 0.01)`，使 `ETA` 首步数据梯度（`g_item=1.87e-10`, `g_wq=4.80e-17`）远小于 `Adam` 耦合 L2 正则项 `l2·p`（`l2=1e-4` 时约 `3.9e-6`，高出 1.2万～657亿倍；`l2=1e-6` 时仍高出 210 倍），参数被自适应归一化后的正则更新指数级压零；**`SDIM` 的 `short_attention.W_q/W_o` 同样坍缩至 `~1e-13`**，仅靠无投影的 LSH `embedding_bag` 长分支逃逸。
   - **AdamW 候选复验**（第 5 节步骤 ⑤）：在 `ML_1MCTR` 上保持模型结构和 `l2=1e-4` 不变，使用 `--optimizer AdamW` 后，`d=16` 的测试 AUC 提升至 `ETA 0.7284 ± 0.0022`、`SDIM 0.7249 ± 0.0038`，仍低于同维度的 DIN 和 DARE。第 6 节列出两种维度的结果。随库主表保留原 Adam 基线。
4. **效率权衡（`code/latency_results.csv`，RTX 4050 纯净单批 `B=1024, L=200`）**：固定 $d_{\text{Repr}}=64$ 将 $d_{\text{Att}}$ 从 64 压至 32、16、8 时，`ML_1MCTR` 延迟 `23.82 → 19.27 (-19.1%) → 17.35 (-27.2%) → 16.30 ms (-31.6%)`，`MINDCTR` 延迟 `24.02 → 19.27 (-19.8%) → 17.67 (-26.4%) → 16.09 ms (-33.0%)`。

---

## 2. 仓库结构

```text
DARE-ReChorus-Reproduction/
├── README.md                              ← 本文件（说明 / 环境 / 完整复现命令 / 结果）
└── code/
    ├── src/
    │   ├── models/context_seq/DARE.py         ★ DAREBase / DARECTR / DARETopK（含 --time_unit_sec 自动校正）
    │   ├── models/BaseContextModel.py         ★ 无损 NumPy __getitems__ 批索引（DataLoader 提速 ~80×）
    │   ├── models/context_seq/ETA.py          ★ 修复右填充掩码、reuse_hash=0、汉明相似度与 -1e9 掩码
    │   ├── models/context_seq/SDIM.py         ★ 修复右填充掩码、mask_long 传递与 embedding_bag offsets
    │   ├── run_rigorous_suite.py              ★ 94 组主实验/消融/效率/敏感性脚本（支持 --overwrite / --out_csv / 相对 ckpt 路径）
    │   ├── run_extra_baselines.py             ★ 40 组内置基线脚本（默认 Adam 保留原路径；非 Adam 如 AdamW 自动隔离权重至 rigorous_opt_<opt>/、含 optimizer 列与续跑键）
    │   ├── run_all_experiments.py             早期探索脚本（已弃用）
    │   └── analysis/
    │       ├── grad_conflict.py               梯度主导与方向冲突观测（--dataset 单数，含 --out_dir）
    │       ├── retrieval_ndcg.py              检索 NDCG@K（--dataset 单数，含 --save_json）
    │       ├── efficiency.py                  纯净单批 B=1024 GPU 延迟评测（--datasets 复数），输出 latency_results.csv
    │       ├── plot_final_figures.py          重绘 fig2/fig3/fig5/fig6（支持 --rigorous_csv/--extra_csv/--latency_csv/--out_dir/--datasets）
    │       ├── plot_dataset_dist.py           重绘 fig_dataset_dist.png（自动识别可用数据集，支持 --datasets）
    │       ├── plot_attn_heatmap_4panel.py    重绘 fig_attn_heatmap_4panel.png（--dataset 单数；自动匹配训练 dropout，strict=True）
    │       ├── plot_retrieval_ndcg_2panel.py  读取 NDCG JSON 重绘 fig4_retrieval_ndcg.png（支持单/双数据集与 --datasets）
    │       ├── plot_radar_profile.py          重绘 fig_radar_profile.png（双数据集必需；支持 --rigorous_csv/--extra_csv/--ndcg_json/--out_dir）
    │       ├── plot_arch_diagram.py           动态读取 α 与延迟重绘 fig_arch_dare_ti.png（支持 --rigorous_csv/--latency_csv/--datasets/--out_dir）
    │       └── plot_results.py                早期 GroceryCTR 硬编码脚本（已弃用）
    ├── scripts/
    │   ├── download_ml1m.py                   下载并解压 MovieLens-1M（启用 HTTPS 证书校验，输出 SHA-256）
    │   └── build_ml1mctr.py                   ★ 修复 UTC 时区、整数 ID 排序、Pandas 4 弃用告警与文件句柄，输出 MD5/SHA-256
    ├── figures/                               报告全部 10 张高清图表（均可由上述脚本复现）
    ├── rigorous_results.csv                   94 组主实验原始结果（已脱敏为相对路径）
    ├── extra_baselines_results.csv            40 组（5 模型 × 8 次）内置基线原始结果
    ├── latency_results.csv                    RTX 4050 实测纯净单批 B=1024 GPU 推理延迟
    └── retrieval_ndcg_results.json            双数据集 NDCG@K 定量评测记录
```

---

## 3. 环境安装

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r code/requirements.txt
```

**已验证依赖版本**（Windows 11 / RTX 4050 Laptop GPU 驱动 `616.56` / Python `3.12.8`）：`torch==2.9.1+cu126`、`numpy==2.5.5`、`pandas==3.1.2`、`scikit-learn==1.10.0`、`scipy==1.18.1`、`matplotlib==3.11.2`、`tqdm==4.70.2`、`pyyaml==6.0.5`、`certifi==2026.11.20`（`code/requirements.txt` 保持宽松下界以兼容不同平台）。

---

## 4. 数据准备

仓库不包含原始数据集与训练权重（`.pt`），可用脚本一键重建 `ML_1MCTR`：

```bash
# (1) ML_1MCTR（必需，强制 UTC 时区与整数 ID 排序；HTTPS 证书校验已启用）
python code/scripts/download_ml1m.py
python code/scripts/build_ml1mctr.py
# 输出：train 983644, dev 5378, test 5180
#       pre-split renumbered users: 6034 | active users (train+dev+test): 6033, max(user_id): 6034, missing IDs: [2947]
#       items 3125, genres 297
```

- **HTTPS 下载**：第 3 节安装的 `code/requirements.txt` 已包含 `certifi`。未设置 `SSL_CERT_FILE` 或 `SSL_CERT_DIR` 时，下载脚本默认使用 `certifi` 的 CA 证书包。旧环境遇到 `CERTIFICATE_VERIFY_FAILED` 时，先在当前虚拟环境运行 `python -m pip install --upgrade certifi`，再重试 `python code/scripts/download_ml1m.py`。
- 若网络需要自定义 CA，请通过 `SSL_CERT_FILE` 或 `SSL_CERT_DIR` 指定受信任的证书，保持 HTTPS 校验开启。也可通过 [GroupLens 官方链接](https://files.grouplens.org/datasets/movielens/ml-1m.zip) 手动下载到 `code/scripts/ml-1m.zip`。先核对本地参考值（`5,917,549` 字节，SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`），一致后再运行下载脚本解压。
- **`ML_1MCTR` 本地校验值**（与本地参考副本 `ReChorus/data/ML_1MCTR` 逐字节 MD5 一致；外部独立官方归档哈希尚待单独核验）：
  - `train.csv`（`39,884,284` B）：`MD5 bd9f90192498513327705fac547b95de` / `SHA-256 e1a4c67b8d84c22a1809d5928cceccc7bc93f204a6d787153f0b1c5900ea4c59`
  - `dev.csv`（`213,663` B）：`MD5 c43859a7793625478a355f3aff1040dd` / `SHA-256 0c2a7730881b15c390244ed3c601e25e5c892c69d5b1f5be8edfefe58cc52877`
  - `test.csv`（`207,892` B）：`MD5 860284442f2e52c527a7ed7624038746` / `SHA-256 ca4f07307dcf40183d76e049075fe2967ed456fb97729b48037b12ad2b9b14b8`
  - `item_meta.csv`（`44,137` B）：`MD5 561235136d5a53ac982b2dfa23bcf77c` / `SHA-256 11f9bf783fe4a5e35f0a1896d6daf2e436d82323a680edff0949aed6a842968e`

**`(2) MINDCTR`（可选，需自行获取微软新闻语料）**：从 <https://msnews.github.io> 获取 `MINDlarge_train.zip` / `MINDlarge_dev.zip` 后，参照 ReChorus 官方 `MIND-large.ipynb` 构建 `code/data/MINDCTR/`。注意预构建 `ReChorus/data/MINDCTR/` 时间戳为 `1000 s` 整数单位，`DARE.py` 会自动检测并设置 `time_unit_sec=1000.0`（亦可显式传 `--time_unit_sec`）。

**各脚本数据集参数口径差异**：
- **使用 `--datasets`（逗号分隔，复数）**：`run_rigorous_suite.py`、`run_extra_baselines.py`、`analysis/efficiency.py`、`analysis/plot_final_figures.py`、`analysis/plot_dataset_dist.py`（省略时自动探测可用数据集）、`analysis/plot_arch_diagram.py`（省略时自动探测 CSV 中数据集）、`analysis/plot_retrieval_ndcg_2panel.py`（省略时自动探测 JSON 中数据集）。
- **使用 `--dataset`（单数）**：`analysis/grad_conflict.py`、`analysis/retrieval_ndcg.py`、`analysis/plot_attn_heatmap_4panel.py`。
- **固定双数据集（无 `--datasets` 参数）**：`analysis/plot_radar_profile.py`（需同时具备 `ML_1MCTR` 与 `MINDCTR` 的 CSV 和 NDCG JSON）。

---

## 5. 一键复现步骤

以下所有命令默认在 `code/src` 目录下执行（从仓库根目录执行需先 `cd code/src`）。

```bash
cd code/src

# ① 主实验 + 消融 + 效率 + K 敏感性（仅 ML_1MCTR 共 51 组；完整 94 组加 ,MINDCTR）
python run_rigorous_suite.py --datasets ML_1MCTR --out_csv ../rigorous_results_rerun.csv --overwrite

# ② 5 个额外框架内置 CTR 基线（默认 Adam，复现随库记录共 20 组；可选复验 ETA/SDIM 的 AdamW 候选见下方可选命令）
python run_extra_baselines.py --datasets ML_1MCTR --out_csv ../extra_baselines_adam_rerun.csv --overwrite

# ③ 机制分析与纯净单批 B=1024 GPU 延迟评测（grad_conflict/retrieval_ndcg 用单数 --dataset，输出到 ../figures_rerun 避免覆盖随库原图）
python analysis/grad_conflict.py --dataset ML_1MCTR --emb_size 16 --out_dir ../figures_rerun
python analysis/retrieval_ndcg.py --dataset ML_1MCTR --emb_size 16 --out_dir ../figures_rerun --save_json ../retrieval_ndcg_results_rerun.json
python analysis/efficiency.py --datasets ML_1MCTR --out_csv ../latency_results_rerun.csv

# ④-a 单数据集必跑绘图（使用本次复跑结果，输出到 ../figures_rerun，不混入随库 MINDCTR，不覆盖随库原图）
python analysis/plot_final_figures.py --datasets ML_1MCTR --rigorous_csv ../rigorous_results_rerun.csv --extra_csv ../extra_baselines_adam_rerun.csv --latency_csv ../latency_results_rerun.csv --out_dir ../figures_rerun
python analysis/plot_dataset_dist.py --datasets ML_1MCTR --out_dir ../figures_rerun
python analysis/plot_arch_diagram.py --datasets ML_1MCTR --rigorous_csv ../rigorous_results_rerun.csv --latency_csv ../latency_results_rerun.csv --out_dir ../figures_rerun
```

**可选 / 补充命令**：

```bash
# ④-b 复刻随库发布图表（默认读取 code/ 下随库双数据集 CSV/JSON，输出到独立目录避免覆盖原图）
python analysis/plot_final_figures.py --out_dir ../figures_repro_bundled
python analysis/plot_arch_diagram.py --out_dir ../figures_repro_bundled
python analysis/plot_retrieval_ndcg_2panel.py --out_dir ../figures_repro_bundled
python analysis/plot_radar_profile.py --out_dir ../figures_repro_bundled  # 需随库双数据集 CSV+JSON

# ④-c 单数据集检索曲线（读取复跑 JSON）
python analysis/plot_retrieval_ndcg_2panel.py --datasets ML_1MCTR --ndcg_json ../retrieval_ndcg_results_rerun.json --out_dir ../figures_rerun

# ④-d 四面板注意力热力图（需要对应数据集及 d=64 seed=0 权重；默认自动匹配训练 dropout：ML=0.2, MIND=0.0，strict=True）
python analysis/plot_attn_heatmap_4panel.py --dataset ML_1MCTR --emb_size 64 --out_dir ../figures_rerun
# 若已准备 MINDCTR 数据与权重：
# python analysis/plot_attn_heatmap_4panel.py --dataset MINDCTR --emb_size 64 --out_dir ../figures_mind

# ⑤ ETA/SDIM 耦合 L2 退化诊断的独立 AdamW 候选复验（不覆盖随库 CSV 与 Adam 权重）
#    - 权重隔离至 code/model/rigorous_opt_adamw/*__opt_adamw.pt（Adam 仍保留在 code/model/rigorous/）
#    - 以下示例使用新的独立输出路径。首次运行写入结果，再次运行跳过已完成任务。
python run_extra_baselines.py --datasets ML_1MCTR --models ETA,SDIM --optimizer AdamW --out_csv ../extra_baselines_adamw_rerun.csv
#    - 如需从头重训，仅对已核实可替换的同源文件加 --overwrite。
python run_extra_baselines.py --datasets ML_1MCTR --models ETA,SDIM --optimizer AdamW --out_csv ../extra_baselines_adamw_rerun.csv --overwrite

# ⑥ 完整双数据集（需自行构建 code/data/MINDCTR/）
# python run_rigorous_suite.py --datasets ML_1MCTR,MINDCTR --out_csv ../rigorous_results_full_rerun.csv --overwrite
# python run_extra_baselines.py --datasets ML_1MCTR,MINDCTR --out_csv ../extra_baselines_full_rerun.csv --overwrite
# python analysis/plot_dataset_dist.py --datasets ML_1MCTR,MINDCTR --out_dir ../figures_full_rerun
```

---

### 额外基线的输出与续跑规则

从 `src` 执行 `run_extra_baselines.py` 时，仅支持下列三个优化器。省略 `--out_csv` 时，脚本会打印实际输出路径。

| 优化器 | 默认 CSV | 权重目录 |
|---|---|---|
| Adam（默认） | `../extra_baselines_results.csv` | `../model/rigorous/` |
| AdamW | `../extra_baselines_adamw_rerun.csv` | `../model/rigorous_opt_adamw/` |
| SGD | `../extra_baselines_sgd_rerun.csv` | `../model/rigorous_opt_sgd/` |

- 随库表路径保留给 Adam。复现实验请用上方的独立 CSV 路径，避免覆盖发布记录。权重按优化器隔离，同一优化器重复训练同一配置会更新对应权重。
- 新表记录 `optimizer`，按数据集、实验组、模型、维度、种子和优化器去重。仅随库默认路径上表头完整、符合历史格式的无 `optimizer` 列旧表可由 Adam 续跑。其他旧表（包括早期复跑 CSV）请保留原件并改用新路径。
- 续跑和覆盖均校验已有非空表的表头和全部行。优化器不符、混合、空白、未知或归属不明时拒绝写入。`--overwrite` 会用所选任务替换整份同源兼容表，未选中的旧行也会被移除。需要保留其他行时请另选新路径。

## 6. 主要实验结果（严格分数据集汇总）

> 下表严格汇总随库原始记录：`code/rigorous_results.csv`（94 行）、`code/extra_baselines_results.csv`（40 行）；延迟（降幅口径为 `100 × (1 − latency_64_8 / latency_64_64)`）与检索详见 `code/latency_results.csv`（16 行）及 `code/retrieval_ndcg_results.json`。**聚合与舍入规则**：多种子均值先直接读取 5 位小数 CSV 原始值（不提前对单种子做 4 位舍入），按 seed 0、1、2 顺序用 `sum(xs) / len(xs)`（与 `pandas.Series.mean()` 等价）计算浮点均值、用样本标准差 `ddof=1` 计算波动（`ML_1MCTR d=16` 下 `TWIN`/`DARE` 样本标准差比 `6.99×`，样本方差比 `48.83×`），最后统一用 Python 3.12.8 IEEE-754 浮点 `f'{x:.4f}'` 格式化。可复算边界示例：`ML_1MCTR d=16 DCNv2` 为 `xs = [0.77671, 0.77494, 0.76270]` → `f'{sum(xs)/len(xs):.4f}'` 得 `0.7715`（浮点均值 `0.7714500000000001`；而精确分数实现的 `statistics.mean(xs)` 得 `0.77145` → `0.7714`）；其余边界值同理：`ML_1MCTR d=64 DARE-TI` `0.79135`→`0.7913`，`CAN d=64` `0.78365`→`0.7836`，`MINDCTR d=64 DARE(64/16)` `0.66865`→`0.6686`。

| 类别 / 模型 | `ML_1MCTR` (`d=16`, 3-seed) | `ML_1MCTR` (`d=64`, s=0) | `MINDCTR` (`d=16`, 3-seed*) | `MINDCTR` (`d=64`, s=0) |
|---|---:|---:|---:|---:|
| DeepFM（非序列） | 0.7793 ± 0.0045 | 0.7800 | 0.6698 ± 0.0021 | 0.6640 |
| DCNv2（非序列） | 0.7715 ± 0.0076 | 0.7829 | 0.6492 ± 0.0037 | 0.6614 |
| FinalMLP（非序列） | 0.7786 ± 0.0082 | 0.7854 | 0.6691 ± 0.0035 | 0.6587 |
| ETA（200，退化诊断†） | 0.5000 ± 0.0000 | 0.5000 | 0.5000 ± 0.0000 | 0.6299 |
| SDIM（200，掩码/偏移修复†） | 0.6325 ± 0.0060 | 0.6136 | 0.6218 ± 0.0058 | 0.6203 |
| CAN（序列-官方） | 0.7794 ± 0.0034 | 0.7836 | 0.6424* | — |
| DIEN（序列-官方） | 0.7818 ± 0.0016 | 0.7881 | 0.6567* | — |
| DIN（序列-官方） | 0.7867 ± 0.0042 | 0.7833 | 0.6475 ± 0.0014 | 0.6536 |
| DIN_200（序列-200） | **0.7898 ± 0.0031** | — | 0.6479* | — |
| TWIN（共享-200） | 0.7886 ± 0.0043 | 0.7786 | 0.6572 ± 0.0039 | 0.6629 |
| TWIN-TI（对照-200，已修复） | 0.7844 ± 0.0013 | 0.7806 | **0.6753 ± 0.0018** | **0.6818** |
| **DARE（解耦-200）** | 0.7872 ± 0.0006 | 0.7870 | 0.6602 ± 0.0042 | 0.6638 |
| **DARE-TI（改进-200，已修复）** | 0.7856 ± 0.0020 | **0.7913** | 0.6642 ± 0.0056 | 0.6647 |
| **DARE (64/16)（非对称）** | — | 0.7852 | — | 0.6686 |

> 注：带 `*` 项在 `MINDCTR` 上仅运行 `seed=0`。带 `†` 项为原随库 `Adam` 耦合 L2 口径下的审计基线：`ETA` 的 4 组 `ML_1MCTR` 模型与 3 组 `MINDCTR d=16` 模型均为单值常量预测退化基线（权重约 `1e-34`），`SDIM` 的 `short_attention` 亦因耦合 L2 坍缩至 `~1e-13`。`TWIN-TI` / `DARE-TI` 在 `MINDCTR` 均为修复 1000× 时间单位后的最新重跑结果。

<p align="center">
  <img src="code/figures/fig2_main_comparison.png" alt="Main Comparison on ML_1MCTR and MINDCTR" width="96%"/>
</p>

### ETA 和 SDIM 的 AdamW 候选结果

第 5 节步骤 ⑤ 使用 `run_extra_baselines.py` 在 `ML_1MCTR` 上运行 8 组配置。下表按本节的舍入规则汇总 `../extra_baselines_adamw_rerun.csv`（相对脚本目录）中的 `test_AUC`。该文件由命令生成，不覆盖随库 Adam 结果。

| 模型 | d=16，种子 0、1、2 的均值 ± 样本标准差 | d=64，种子 0 |
|---|---:|---:|
| ETA | 0.7284 ± 0.0022 | 0.7291 |
| SDIM | 0.7249 ± 0.0038 | 0.7235 |

早期独立诊断脚本使用不同的训练循环。这里统一报告公开命令的结果。上游 ReChorus 的 `dnn` 仍遗漏目标物品与用户/上下文嵌入，因此这两项仅作诊断对照。

---

## 7. 可复现性边界与已知上游限制说明

1. **时区、ID 排序与校验值**：`build_ml1mctr.py` 已修复显式 `tz=timezone.utc` 与整数 ID 排序，生成的 4 个 CSV 与本地参考副本 `ReChorus/data/ML_1MCTR` MD5 逐字节一致（具体哈希见第 4 节；外部独立官方归档哈希仍待单独核验）。构建日志中 `6,034` 为划分前重编号用户数，`train+dev+test` 实际活跃用户为 `6,033`（缺失 ID `2947`，`max(user_id)=6,034`）。
2. **上游 `ContextSeqReader.py` 在 `MINDCTR` 上的重复键膨胀**：`MINDCTR` 原始 CSV 含 `79,740` 条重复 `(user_id, item_id, time)` 记录（因时间戳以 1000 s 整数截断），而 ReChorus 原版 `ContextSeqReader.py` 按该三元组做 `pd.merge`，使 `train/dev/test` 分别由 `2,774,905 / 273,536 / 131,067` 膨胀至 `2,823,164 / 276,993 / 133,027`（测试集 `+1,960` 行、正样本率 `0.03612 → 0.03566`），且 `93.95%` 测试样本的 `pos-1` 历史与当前目标同时间戳（`dt=0`，同曝光）。为保持与既有 43 组 `MINDCTR` 实验口径一致，本仓库保留上游 `ContextSeqReader.py` 原样并在此透明披露。
3. **小测试集单种子方差**：`ML_1MCTR` 测试集仅 `256` 名用户（`5,180` 行），且 `utils.init_seed` 未启用 `torch.use_deterministic_algorithms(True)`，因此不同 GPU/PyTorch 下单种子（`d=64`、消融、K 敏感性）会出现 `±0.005–0.011` 波动，而多种子与机制指标（梯度主导/冲突、时间衰减率 `α`、TWIN/DARE-TI 检索 NDCG）稳定性更高。
4. **延迟口径**：`rigorous_results.csv` 的 `infer_ms_per_batch` 为训练后 `B=2048` 附带测量（`d=64` 高维在 6GB 显存上偶发显存溢出抖动），**所有延迟对比请以纯净单批 `B=1024` 的 `code/latency_results.csv`（或本次复跑的 `code/latency_results_rerun.csv`）为准**。
5. **MINDCTR 语料与 `AdamW` 未重跑范围**：受限于微软语料许可，仓库不直接分发原始新闻文件，亦未附带原始 1000s 截断构建脚本。`ETA/SDIM` 的 `AdamW` 候选复验目前仅在 `ML_1MCTR` 完成，尚未重跑 `MINDCTR` 及其他基线模型的 `AdamW` 对照。

---

## 8. 参考文献

- Feng N, Pan J, Wu J, et al. *Long-Sequence Recommendation Models Need Decoupled Embeddings*. ICLR 2025.
- Li J, Li H, He Z, et al. *ReChorus 2.0: A Modular and Task-Flexible Recommendation Library*. RecSys 2024: 454-464.
- MovieLens-1M (GroupLens); MIND (Microsoft News Dataset).
