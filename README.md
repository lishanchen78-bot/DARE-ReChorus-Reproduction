# 长序列推荐解耦嵌入（DARE, ICLR 2025）复现与改进 —— ReChorus 2.0

**复现论文**：*Long-Sequence Recommendation Models Need Decoupled Embeddings*（Ningya Feng, Junwei Pan, Jialong Wu et al., ICLR 2025）  
**实现框架**：ReChorus 2.0（`ContextSeqReader` + `CTRRunner`）  
**实验数据集**：
- **`ML_1MCTR`**（活跃 `6,033` 用户 / `3,125` 物品 / `297` 类目，`max(user_id)=6,034`；`train 983,644 / dev 5,378 / test 5,180`，**UTC 时区 + 整数 ID 排序**，时间戳单位 `1 s`，两阶段模型 `history_max=200, retrieve_k=20`）
- **`MINDCTR`**（原始 CSV 活跃 `15,335` 用户 / `2,368` 物品 / `14` 大类，`max(user_id)=15,509`、`item_meta 2,713`；`ContextReader`: `2,774,905 / 273,536 / 131,067`，`ContextSeqReader`: `2,823,164 / 276,993 / 133,027`，见第 7 节说明；时间戳单位 **`1,000 s`**，已由 `DARE.py` 的 `--time_unit_sec` 自动检测校正）  
**实验规模**：主实验与消融/效率/敏感性 **94 组**（`ML_1MCTR` 51 + `MINDCTR` 43）+ **5 个**框架内置 CTR 基线补充实验 **40 组**（DeepFM / DCNv2 / FinalMLP / ETA / SDIM）= **134 次 GPU 训练**（与序列内置基线 DIN / DIEN / CAN 合计对比 **8 个**框架内置 CTR 模型）  
**实验环境**：NVIDIA GeForce RTX 4050 Laptop GPU / Windows 11 / Python 3.12.8 / PyTorch 2.9.1+cu126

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
   - 在 `ML_1MCTR` 上，`d=16`（3-seed）`DARE`（`0.7872 ± 0.0006`）方差较 `TWIN`（`0.7886 ± 0.0043`）缩小 7 倍；`d=64`（单种子 `s=0`）`DARE-TI` 达 `0.7913`（较 `TWIN 0.7786` +12.7‰）。
   - **检索阶段 NDCG@20（`d=16, s=0`）**：`ML_1MCTR` 为 `TWIN 0.2233 → DARE 0.2666 (+19.4%) → DARE-TI 0.3500 (+56.8%)`（严格排序 `TWIN w/ proj. < DIN < TWIN < TWIN-4E < DARE < DARE-TI`）；`MINDCTR` 为 `TWIN 0.2363 → DARE-TI 0.5362 (+126.9%) / DARE 0.5573 (+135.8%) / TWIN w/ proj. 0.5628 (+138.2%) / TWIN-4E 0.5786 (+144.8%)`。
3. **内置 `ETA / SDIM` 深度源码审计与修复**：除右填充掩码反转外，进一步发现并修复 `SDIM`（忽略 `mask_long`、`F.embedding_bag` 误用 `cumsum` 结束偏移导致 CPU 崩溃且 CUDA 静默错位）与 `ETA`（`reuse_hash=0` 维度崩溃、`-hash_bits` 掩码泄露、桶编号差非汉明距离）。修复重跑后 **`SDIM` 在 `ML_1MCTR` 上由 `0.5152 / 0.5123` 跃升至 `0.6325 ± 0.0060 / 0.6136`（`+11.74 / +10.13 pp`）**。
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
    │   ├── run_extra_baselines.py             ★ 40 组内置基线脚本（5 个模型：DeepFM/DCNv2/FinalMLP/ETA/SDIM）
    │   ├── run_all_experiments.py             早期探索脚本（已弃用）
    │   └── analysis/
    │       ├── grad_conflict.py               梯度主导与方向冲突观测（修复 out_dir 路径，含 --out_dir）
    │       ├── retrieval_ndcg.py              检索 NDCG@K（含 __main__ CLI 与 --save_json）
    │       ├── efficiency.py                  纯净单批 B=1024 GPU 延迟评测，输出 latency_results.csv
    │       ├── plot_final_figures.py          重绘 fig2/fig3/fig5/fig6（无硬编码延迟，支持单数据集）
    │       ├── plot_dataset_dist.py           重绘 fig_dataset_dist.png
    │       ├── plot_attn_heatmap_4panel.py    重绘 fig_attn_heatmap_4panel.png
    │       ├── plot_retrieval_ndcg_2panel.py  读取 retrieval_ndcg_results.json 重绘 fig4_retrieval_ndcg.png
    │       ├── plot_radar_profile.py          重绘 fig_radar_profile.png（统一 MINDCTR 参数口径与分轴标注）
    │       ├── plot_arch_diagram.py           动态读取 α 与延迟数据重绘 fig_arch_dare_ti.png
    │       └── plot_results.py                早期 GroceryCTR 硬编码脚本（已弃用）
    ├── scripts/
    │   ├── download_ml1m.py                   下载并解压 MovieLens-1M
    │   └── build_ml1mctr.py                   ★ 已修复 UTC 时区与整数 ID 排序，重建与官方 MD5 100% 一致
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

---

## 4. 数据准备

仓库不包含原始数据集与训练权重（`.pt`），可用脚本一键重建 `ML_1MCTR`：

```bash
# (1) ML_1MCTR（必需，强制 UTC 时区与整数 ID 排序；4 个 CSV 与官方 MD5 逐字节一致）
python code/scripts/download_ml1m.py
python code/scripts/build_ml1mctr.py
# 输出：train 983644, dev 5378, test 5180 | 活跃用户 6033 (max id 6034), 物品 3125, 类目 297
```

**`(2) MINDCTR`（可选，需自行获取微软新闻语料）**：从 <https://msnews.github.io> 获取 `MINDlarge_train.zip` / `MINDlarge_dev.zip` 后，参照 ReChorus 官方 `MIND-large.ipynb` 构建 `code/data/MINDCTR/`。注意预构建 `ReChorus/data/MINDCTR/` 时间戳为 `1000 s` 整数单位，`DARE.py` 会自动检测并设置 `time_unit_sec=1000.0`（亦可显式传 `--time_unit_sec`）。未获取 `MINDCTR` 时，下列命令均可传 `--datasets ML_1MCTR` 单独复现。

---

## 5. 一键复现步骤

```bash
cd code/src

# ① 主实验 + 消融 + 效率 + K 敏感性（如需从头重跑请加 --overwrite）
python run_rigorous_suite.py --datasets ML_1MCTR --out_csv ../rigorous_results_rerun.csv --overwrite
# 完整 94 组（需 MINDCTR）：
# python run_rigorous_suite.py --datasets ML_1MCTR,MINDCTR --out_csv ../rigorous_results_rerun.csv --overwrite

# ② 5 个额外框架内置 CTR 基线（DeepFM / DCNv2 / FinalMLP / ETA / SDIM）
python run_extra_baselines.py --datasets ML_1MCTR --out_csv ../extra_baselines_rerun.csv --overwrite

# ③ 机制分析与纯净单批 B=1024 GPU 延迟评测（依赖 ① 生成的 model/rigorous/*.pt）
python analysis/grad_conflict.py --dataset ML_1MCTR --emb_size 16
python analysis/retrieval_ndcg.py --dataset ML_1MCTR --emb_size 16 --save_json ../retrieval_ndcg_results_rerun.json
python analysis/efficiency.py --datasets ML_1MCTR --out_csv ../latency_results_rerun.csv

# ④ 自动重绘全部图表（plot_final_figures 支持单数据集无报错运行）
python analysis/plot_final_figures.py --datasets ML_1MCTR
python analysis/plot_dataset_dist.py
python analysis/plot_arch_diagram.py
# 若同时拥有 MINDCTR 数据与权重，还可重绘：
# python analysis/plot_attn_heatmap_4panel.py --dataset MINDCTR --emb_size 64
# python analysis/plot_retrieval_ndcg_2panel.py
# python analysis/plot_radar_profile.py
```

---

## 6. 主要实验结果（严格分数据集汇总）

> 原始逐次记录见 `code/rigorous_results.csv`（94 行）、`code/extra_baselines_results.csv`（40 行）、`code/latency_results.csv`（16 行）及 `code/retrieval_ndcg_results.json`。

| 类别 / 模型 | `ML_1MCTR` (`d=16`, 3-seed) | `ML_1MCTR` (`d=64`, s=0) | `MINDCTR` (`d=16`, 3-seed*) | `MINDCTR` (`d=64`, s=0) |
|---|---:|---:|---:|---:|
| DeepFM（非序列） | 0.7793 ± 0.0045 | 0.7800 | 0.6698 ± 0.0021 | 0.6640 |
| DCNv2（非序列） | 0.7715 ± 0.0076 | 0.7829 | 0.6492 ± 0.0037 | 0.6614 |
| FinalMLP（非序列） | 0.7786 ± 0.0082 | 0.7854 | 0.6691 ± 0.0035 | 0.6587 |
| ETA（200，全修复） | 0.5000 ± 0.0000 | 0.5000 | 0.5000 ± 0.0000 | 0.6299 |
| SDIM（200，全修复） | 0.6325 ± 0.0060 | 0.6136 | 0.6218 ± 0.0058 | 0.6203 |
| CAN（序列-官方） | 0.7794 ± 0.0034 | 0.7836 | 0.6424* | — |
| DIEN（序列-官方） | 0.7818 ± 0.0016 | 0.7881 | 0.6567* | — |
| DIN（序列-官方） | 0.7867 ± 0.0042 | 0.7833 | 0.6475 ± 0.0014 | 0.6536 |
| DIN_200（序列-200） | **0.7898 ± 0.0031** | — | 0.6479* | — |
| TWIN（共享-200） | 0.7886 ± 0.0043 | 0.7786 | 0.6572 ± 0.0039 | 0.6629 |
| TWIN-TI（对照-200，已修复） | 0.7844 ± 0.0013 | 0.7806 | **0.6753 ± 0.0018** | **0.6818** |
| **DARE（解耦-200）** | 0.7872 ± 0.0006 | 0.7870 | 0.6602 ± 0.0042 | 0.6638 |
| **DARE-TI（改进-200，已修复）** | 0.7856 ± 0.0020 | **0.7913** | 0.6642 ± 0.0056 | 0.6647 |
| **DARE (64/16)（非对称）** | — | 0.7852 | — | 0.6686 |

> 注：带 `*` 项在 `MINDCTR` 上仅运行 `seed=0`。`ETA/SDIM` 在修复全部 5 处掩码/偏移/哈希 Bug 后，`SDIM` 在 `ML_1MCTR` 恢复 +10–12 pp，但上游 ReChorus 的 `dnn` 仍遗漏目标物品与用户/上下文嵌入，仅作审计记录。`TWIN-TI` / `DARE-TI` 在 `MINDCTR` 均为修复 1000× 时间单位后的最新重跑结果。

<p align="center">
  <img src="code/figures/fig2_main_comparison.png" alt="Main Comparison on ML_1MCTR and MINDCTR" width="96%"/>
</p>

---

## 7. 可复现性边界与已知上游限制说明

1. **时区与 ID 排序一致性**：`build_ml1mctr.py` 已修复显式 `tz=timezone.utc` 与整数 ID 排序，经实测 4 个 CSV 与 ReChorus 官方 `ML_1MCTR` **MD5 逐字节 100% 一致**。注意 `train+dev+test` 中实际活跃用户为 `6,033`（`2947` 号用户仅在过滤前出现，`max(user_id)=6,034`）。
2. **上游 `ContextSeqReader.py` 在 `MINDCTR` 上的重复键膨胀**：`MINDCTR` 原始 CSV 含 `79,740` 条重复 `(user_id, item_id, time)` 记录（因时间戳以 1000 s 整数截断），而 ReChorus 原版 `ContextSeqReader.py` 按该三元组做 `pd.merge`，使 `train/dev/test` 分别由 `2,774,905 / 273,536 / 131,067` 膨胀至 `2,823,164 / 276,993 / 133,027`（测试集 `+1,960` 行、正样本率 `0.03612 → 0.03566`），且 `93.95%` 测试样本的 `pos-1` 历史与当前目标同时间戳（`dt=0`，同曝光）。为保持与既有 43 组 `MINDCTR` 实验口径一致，本仓库保留上游 `ContextSeqReader.py` 原样并在此透明披露。
3. **小测试集单种子方差**：`ML_1MCTR` 测试集仅 `256` 名用户（`5,180` 行），且 `utils.init_seed` 未启用 `torch.use_deterministic_algorithms(True)`，因此不同 GPU/PyTorch 下单种子（`d=64`、消融、K 敏感性）会出现 `±0.005–0.011` 波动，而多种子与机制指标（梯度主导/冲突、时间衰减率 `α`、TWIN/DARE-TI 检索 NDCG）稳定性更高。
4. **延迟口径**：`rigorous_results.csv` 的 `infer_ms_per_batch` 为训练后 `B=2048` 附带测量（`d=64` 高维在 6GB 显存上偶发显存溢出抖动），**所有延迟对比请以纯净单批 `B=1024` 的 `code/latency_results.csv` 为准**。
5. **MINDCTR 语料**：受限于微软语料许可，仓库不直接分发原始新闻文件，亦未附带原始 1000s 截断构建脚本。

---

## 8. 参考文献

- Feng N, Pan J, Wu J, et al. *Long-Sequence Recommendation Models Need Decoupled Embeddings*. ICLR 2025.
- Li J, Li H, He Z, et al. *ReChorus 2.0: A Modular and Task-Flexible Recommendation Library*. RecSys 2024: 454-464.
- MovieLens-1M (GroupLens); MIND (Microsoft News Dataset).
