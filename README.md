# 2026TAAC-KDDCUP

> 🏆 **最终榜单分数: lbauc 0.8276**（提升 +2%）
>
> **任务:** 基于用户行为序列、用户/商品静态特征和稠密统计特征，预估点击后转化率。以AUC of ROC指标作为唯一排名标准。

---

## 项目结构

```
TAAC2026/
├── README.md                          # 本文件
├── baseline/                          # 官方基线
│   ├── train.py / infer.py            # 训练与推理入口
│   ├── model.py                       # PCVRHyFormer 模型定义
│   ├── dataset.py                     # Parquet 迭代式数据集
│   ├── trainer.py                     # 训练循环 + 双优化器
│   ├── utils.py                       # 日志器、早停、Focal Loss
│   ├── ns_groups.json                 # NS 特征分组配置
│   └── run.sh                         # 启动脚本
├── baseline_e28_e24_item_ns_seq_din/  # 最高分方案 (lbauc 0.8276)
│   ├── train.py / infer.py
│   ├── model.py                       # + TargetAttention + SplitUserDenseTokenizer
│   ├── dataset.py                     # + dense clip/log1p + UTC8 日历特征
│   ├── trainer.py                     # + AMP bf16/fp16 支持
│   ├── utils.py
│   ├── ns_groups.json
│   └── run.sh
```

---

### 训练集

总样本数量为100万，每条样本包含以下6类特征：

| Category                 | Count | Dateset                 | Description                                                  |
| :----------------------- | :---- | :---------------------- | :----------------------------------------------------------- |
| ID & Label               | 5     | `int64` / `int32`       | Core identifiers, label, and timestamp.                      |
| User Int Features        | 46    | `int64` / `list<int64>` | Discrete user features, including both single-value scalar features (such as age, gender, etc.) and multi-value array features (like marital status, etc.), describing user basic attributes and preferences. |
| User Dense Features      | 10    | `list<float>`           | Continuous-valued user features, including embeddings and other aligned signals for some corresponding integer features. |
| Item Int Features        | 14    | `int64` / `list<int64>` | Discrete item features, including item categories, types, and other basic information, as well as multi-label information for items. |
| Domain Sequence Features | 45    | `list<int64>`           | Behavioral sequence features from 4 domains.                 |

------

## 方案架构

### 模型: PCVRHyFormer

一种融合了以下技术的混合 Transformer 点击率/转化率预估模型：

- **RankMixer** 分词器：处理非序列（NS）离散特征
- **多序列 HyFormer** 模块：带 RoPE 旋转位置编码
- **DIN 风格 TargetAttention**：面向目标商品的兴趣提取

```
                          ┌──────────────────────────────┐
 User Int ─→ RankMixer ───┤                              │
 User Dense → SplitTok ───┤                              │
 Item Int ─→ RankMixer ───┤─ NS Tokens ─→ QGen ─→ HyFormer ×2
 UTC8 Time → Embed+Proj ──┤                              │
                          └──────────────────────────────┘
                                          │
                           ┌──────────────┼──────────────┐
                           ↓                             ↓
                    全局兴趣 (D)               编码后的行为序列
                           │                             │
                           │                    TargetAttention (DIN)
                           │                     item-NS 作为 Query
                           │                             │
                           └──────────┬──────────────────┘
                                      ↓
                       局部兴趣 (D) + 全局兴趣 (D)
                                      ↓
                          分类器 (2D → D → 1)
                                      ↓
                                    logit
```

---

## 相对基线的主要改进

### 1. 数据处理

| 改进项 | Baseline | E28 (最高分) | 效果 |
|:------------|:---------|:-----------|:------|
| 稠密特征分位数截断 | ✗ 原始值 | ✓ 按 99% 分位数裁剪 | 消除长尾噪声 |
| 稠密特征 log1p 平滑 | ✗ 无 | ✓ `ln(1+x)` 变换 | 压缩数值范围，稳定梯度 |
| 截断统计量传递到验证/测试集 | 无 | ✓ 通过 `user_dense_clip_values` | 保证各数据分片预处理一致 |

```python
# E28 稠密特征预处理流水线
np.clip(padded, 0.0, clip_value)   # 第一步: 裁剪极端值
np.log1p(padded)                    # 第二步: log1p 平滑
```

### 2. 特征工程

| 特征 | Baseline | E28 (最高分) | 说明 |
|:--------|:--------:|:----------:|:------------|
| UTC+8 小时 | ✗ | ✓ | 24 类: 日内周期性 |
| UTC+8 星期 | ✗ | ✓ | 7 类: 工作日 vs 周末 |
| UTC+8 周编号 | ✗ | ✓ | 53 类: 长期季节性 |
| 拆分稠密 Tokenizer | 1 个全局 token | 3 个语义 token | `dense_61`、`dense_87`、`dense_aligned` |

**Split Dense Tokenizer** 按语义来源将 user dense 特征分组：

| Token | FID | 维度 | 语义 |
|:------|:-----|:---:|:----------|
| `dense_61` | 61 | 256 | 预训练固定维度 embedding |
| `dense_87` | 87 | 320 | 预训练固定维度 embedding |
| `dense_aligned` | 62-66, 89-91 | 342 | 统计类特征（曝光、点击等） |

每组先做 L2 归一化再投影，避免不同尺度特征互相干扰。

### 3. 模型架构

**核心新增: DIN 风格 TargetAttention**

架构上最关键的创新是 **DIN（Deep Interest Network）** 风格的目标注意力模块：

```python
class TargetAttention(nn.Module):
    """以 Item-NS token 作为 Query，对所有编码后的用户行为序列做注意力。"""
    def forward(self, query_tokens, key_value, key_padding_mask):
        # query_tokens: item NS tokens (B, N_item, D)  ← "我们要给哪个商品打分？"
        # key_value: 编码后的全部行为序列 (B, L, D)     ← "用户历史上做了什么？"
        q = self.q_proj(query_tokens)      # 商品 → Query
        k = self.k_proj(key_value)         # 行为 → Key
        v = self.v_proj(key_value)         # 行为 → Value

        scores = matmul(q, k.T) * scale    # 商品与每条行为的相关性
        weights = softmax(mask(scores))    # 注意力权重
        attended = matmul(weights, v)      # 加权聚合行为表征
        return norm(attended.mean(dim=1))  # 聚合多个 item-NS query → 局部兴趣
```

**设计动机：**
- Baseline 的 HyFormer 通过 Q-token Cross-Attention 产生的是**全局用户兴趣**
- DIN 额外提取了一个**面向当前目标商品的局部兴趣**
- 两者拼接：`[全局兴趣, 局部兴趣]` → `2D` → 分类器
- 契合 DIN 论文的核心洞见：*"用户对不同目标商品的兴趣是不同的"*

**分类器变化：**

| 组件 | Baseline | E28 |
|:----------|:--------:|:---:|
| 输入维度 | `d_model` (64) | `2 × d_model` (72) |
| 结构 | `D→D→SiLU→Dropout→1` | `2D→D→SiLU→Dropout→1` |

### 4. 工程实现

| 改进项 | Baseline | E28 (最高分) |
|:------------|:--------:|:----------:|
| 混合精度 | ✗ 仅 FP32 | ✓ BF16 autocast + GradScaler |
| 训练速度 | 1× | ~1.5-2×（Tensor Core 加速） |
| GPU 显存 | 较高 | 约降低 50% |
| `d_model` | 64 | **72**（AMP 节省显存后才能放下） |
| NS token 数量 | 8 (5+1+2) | **10** (4+3+2+1) |
| T 约束 | T=16, d_model=64 | T=18, d_model=72 |

**AMP 训练步骤：**

```python
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    logits = self.model(model_input)
    loss = F.binary_cross_entropy_with_logits(logits, label)

self.scaler.scale(loss).backward()
self.scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
self.scaler.step(optimizer)
self.scaler.update()
```

---

## 🚀 快速开始

### 环境配置

```bash
# Python 3.9+, PyTorch 2.x, CUDA 11.8+
pip install torch numpy pandas pyarrow scikit-learn tqdm tensorboard
```

### 数据格式

训练数据以 **Parquet** 文件存储，并附带一份 `schema.json` 描述特征布局：

```
data/
├── part_000.parquet
├── part_001.parquet
├── ...
└── schema.json
```

Schema 结构说明：
- `user_int`: `[[fid, vocab_size, dim], ...]` — 用户离散特征
- `item_int`: `[[fid, vocab_size, dim], ...]` — 商品离散特征
- `user_dense`: `[[fid, dim], ...]` — 用户连续特征
- `seq`: `{domain: {prefix, ts_fid, features: [[fid, vocab_size], ...]}}` — 行为序列

### 训练

```bash
# Baseline
cd baseline
bash run.sh

# 最高分模型 (E28)
cd baseline_e28_e24_item_ns_seq_din
bash run.sh
```

或使用自定义路径：

```bash
python train.py \
    --data_dir /path/to/train/parquet \
    --ckpt_dir /path/to/checkpoints \
    --log_dir /path/to/logs \
    --d_model 72 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 4 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --amp --amp_dtype bf16 \
    --dense_clip_quantile 0.99 \
    --dense_log1p \
    --use_time_calendar_token
```

### 推理

```bash
export MODEL_OUTPUT_PATH=/path/to/checkpoint/global_stepN.layer=2.head=4.hidden=72
export EVAL_DATA_PATH=/path/to/test/parquet
export EVAL_RESULT_PATH=/path/to/output

python infer.py
```

---

## ⚙️ 关键超参数 (E28)

| 参数 | 取值 | 说明 |
|:----------|:-----:|:------------|
| `d_model` | 72 | 骨干网络隐藏维度 |
| `emb_dim` | 64 | 单张 Embedding 表的维度 |
| `num_queries` | 2 | 每个序列域的 Query token 数 |
| `num_hyformer_blocks` | 2 | HyFormer 模块堆叠层数 |
| `num_heads` | 4 | 多头注意力头数 |
| `seq_encoder_type` | `transformer` | 序列编码器类型 |
| `ns_tokenizer_type` | `rankmixer` | NS 分词器类型 |
| `user_ns_tokens` | 4 | 用户 NS token 数量 |
| `item_ns_tokens` | 2 | 商品 NS token 数量 |
| `dense_clip_quantile` | 0.99 | 稠密特征截断分位数 |
| `dense_log1p` | True | 截断后是否应用 log1p |
| `use_time_calendar_token` | True | UTC+8 日历时间 NS token |
| `use_time_buckets` | True | 序列时间差桶 (65 个) |
| `amp` / `amp_dtype` | True / `bf16` | 自动混合精度 |
| `lr` (dense) | 1e-4 | AdamW 学习率 |
| `sparse_lr` | 0.05 | Adagrad 学习率（Embedding 表） |
| `batch_size` | 256 | 单卡批大小 |
| `dropout_rate` | 0.01 | 骨干网络 Dropout 率 |
| `loss_type` | `bce` | BCEWithLogitsLoss |
| `rank_mixer_mode` | `full` | Token 混合 + 逐 token FFN |

---

## 📈 消融路径

最高分方案 (E28) 是通过以下递进式改进逐步达到的：

```
baseline
  ├→ E17: + UTC+8 日历时间 NS token                        → 0.8238 (+0.016)
  ├→ E20: + AMP BF16 训练                                  → 0.8239 (+0.0001)
  ├→ E23: + 稠密特征分位数截断 + log1p                       → 0.8240 (+0.0001)
  ├→ E24: + SplitUserDenseTokenizer (1→3 个稠密 token)      → 0.8271 (+0.003)
  └→ E28: + DIN TargetAttention (item-NS 编码序列注意力) ⭐  → 0.8276 (+0.001)
```

**核心结论:** 虽然每项改进单独看收益不大，但更优的数据预处理 + 更丰富的特征表示 + 面向目标商品的注意力架构，三者叠加产生了 **+2%lbauc** 的可观收益。

---

## 📝 参考文献

- HyFormer / RankMixer: 面向推荐系统的 Token 混合架构
- [DIN: Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978) (KDD 2018)
- [MultiEpoch: Reusing Training Data for CTR Prediction](https://arxiv.org/abs/2305.19531)
- Rotary Position Embedding (RoPE): [RoFormer](https://arxiv.org/abs/2104.09864)

---

## 许可证

本项目仅供研究目的发布。各实验目录中均包含完整代码。

---

*本文档为赛后总结生成，用于将方案开源。*
