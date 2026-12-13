# 2026-12-13 数据丢失事件与恢复方案

- 事件时间：2026-12-13（Asia/Shanghai）
- 服务器：`10.123.0.45`（原 S4000 环境）
- 状态：**已确认服务器不可登录，服务器与 NFS 上的数据全部丢失**
- 影响版本：`e2e-baseline-v1`（`5ea7b5a`）至 `b787f21` 的历史实验
- 原则：**不把 Git 中的历史摘要当作可复现结果；不伪造丢失的数据；不覆盖新环境的证据。**

## 1. 已确认的事实

- SSH 端口可达，但三套 host key 均与旧记录不同；
- 旧 `group11` 密码和旧 SSH key 均被拒绝；
- 用户确认：服务器已不可用，服务器上的数据全部丢失；
- 旧 Qdrant `6333` 不再可达；
- `/tmp/agr/venv` 是临时目录，必然丢失。

## 2. 仍然保留的内容（Git / 本地）

| 内容 | 位置 | 说明 |
|---|---|---|
| 代码、配置、测试、脚本 | Git `main` | 最新 `b787f21`（含 P1 MRR 修复） |
| 工程文档 | `docs/` | 设计、E2E、P1、路线图、运行手册 |
| 528 条人工复核结果 | `docs/phase7/v1.0/human_review_v1.0_filled.csv` | 含 sample_id/query/decision/notes；**不含 profile/target 标签** |
| 冻结清单/统计 | `docs/phase7/v1.0/*.json` | 2,224 条的汇总与 manifest，不是逐样本数据 |
| E2E 摘要与 trace | `docs/e2e/` | 4 个演示请求的脱敏 trace/summary |
| P1 汇总 | `docs/phase7/v1.0/reranker_p1_top10*.json` | 仅聚合指标；逐样本排名未保存 |
| 人工协议/审计文档 | `docs/phase7/` | 可重建流程，但不能复原已丢的原始样本 |

## 3. 已丢失、且 Git 无法恢复的内容

| 内容 | 影响 |
|---|---|
| Amazon All_Beauty 原始 metadata/reviews | 需重新下载、重新构建 catalog |
| `catalog/all_beauty_v2`（products/texts） | 需重建 |
| E5 embedding + FAISS index（112,590 商品） | 需重建 |
| 2,224 条最终 `samples/queries/labels` JSONL | **无法从 Git 恢复**；只有 528 条人工复核 CSV，缺 profile/target |
| 2,551 条 Query/Auditor 中间产物 | 丢失 |
| Qwen3 / E5 / multilingual-e5 模型缓存 | 可重新下载 |
| Qdrant `agr_user_memory` 数据 | 测试记忆丢失；可重建，非关键 |
| TIGER RQ-VAE/生成器权重与 Semantic ID 表 | 丢失；TIGER 已 D11 No-Go，不阻塞 E5-only 重建 |
| 完整 E2E trace（NFS `runs/e2e`） | 仅保留 `docs/e2e/` 的摘要；完整 JSONL 丢失 |
| P1 逐样本 E5/rerank 排名 | 丢失；旧 MRR 口径本来就无效，需重建后重跑 |
| 服务器 venv | `/tmp` 临时目录，需 bootstrap |

## 4. 对历史结论的影响

- **E2E 历史结果**（STOP/REPLAN/Generator/Memory）仍可作为“曾经真实执行过”的证据，
  因为 trace/summary 在 Git；但**当前不能复现**，不能声称服务仍在线。
- **P1 指标**是历史聚合结果，不是可重算的资产；MRR 旧口径已标记无效。重建后必须：
  - 使用相同数据版本/配置；
  - 用修复后的 `--ranks-out` 保存逐样本排名；
  - 重新报告，不直接引用旧数字。
- **2,224 条 v1.0 数据集无法原样恢复**：没有 samples/queries/labels JSONL，只有 528 条
  人工复核 CSV。重建应命名为 **v1.1**，不能冒充 v1.0。

## 5. 恢复路线

### R0：新环境确认（先做）

- 新服务器/本地 CPU 的 CPU、内存、磁盘、网络、API key；
- 建议至少 100 GB 可用磁盘（原始数据 + 模型 + 索引 + 评测）；
- 确认是否允许重新下载 Amazon Reviews 2023 和 HuggingFace 模型。

### R1：代码与基础检索恢复（约 2–4 小时，视网络）

```bash
git clone git@github.com:Bowen-mantou/agentic-generative-recommendation.git
cd agentic-generative-recommendation
git checkout b787f21   # 或最新 main
bash scripts/bootstrap_s4000.sh   # 已包含 workflow/memory 依赖
```

然后重新下载 All_Beauty、构建 catalog、E5 embedding 和 FAISS index；用单元测试和
`agr search` 验证 112,590 商品与 768 维。

### R2：E2E 恢复（约 1 小时 + 模型下载）

- 设置 `DEEPSEEK_API_KEY` / `HF_HOME`；
- 重新跑 `agr recommend` 的 STOP、REPLAN、feedback 三个场景；
- 用新的 request/trace ID，保存 summary + trace 到 `docs/e2e/`；
- 不复制旧 trace 冒充新运行。

### R3：评测集 v1.1（数小时到数天，取决于 API 与人工）

- 重新执行协议 A–D：时间审计、Profile、Query Generator、Auditor、校验；
- 用现有 528 条人工 CSV 作为**重叠种子**，不能假设新 Query 与旧 sample_id 一致；
- 重新冻结 manifest，版本改为 `v1.1`；明确人工复核覆盖数；
- 不宣称重建出了原来的 2,224 条。

### R4：重跑 P1（Top-10 + 修复后的 MRR）

- 使用修复后的 `scripts/evaluate_reranker_p1.py`；
- 保存 `--ranks-out` 逐样本排名；
- NDCG/Recall/MRR 必须同预算；
- Top-100 需 GPU/并行预算决策。

### R5：防再次丢失

- 原始数据/索引/模型放对象存储或带快照的 NFS，**不依赖单台服务器 `/tmp`**；
- 每次冻结生成 `manifest.json` + SHA-256 + 行数 + 维度；
- 重要 trace/摘要进 Git，完整 trace 进可恢复存储；
- 定期做恢复演练；服务器重建后先核对 checksums，再跑实验。

## 6. 需要负责人确认

1. 新服务器/本地 CPU 用哪个？是否有 GPU/存储/网络限制？
2. 是否重新下载 Amazon Reviews 2023 和 HuggingFace 模型？
3. 评测集重建为 **v1.1** 是否可接受（无法原样恢复 v1.0 的逐样本文件）？
4. 人工复核预算：是否沿用 528 条 CSV，还是重新抽检？
5. P1 是否先做 500 条 Top-100 分层子集，再决定全量？

> 结论：**代码和文档可恢复；数据和模型必须重建；旧指标只能作为历史证据。**
> 在 R0–R2 完成前，不继续声称 E2E/P1 可复现。
