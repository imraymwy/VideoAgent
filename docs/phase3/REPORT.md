# Phase 3 技术验收记录

**技术建议 LIMITED-GO，待人工验收。** 可采用有界采样、源 PTS 证据、按需视觉建库和任务内去重。E2 适合作为可选观察策略；开放场景事件定位的可靠性仍不足。

已按冻结协议完成 3 个视频、15 道题、两种候选来源、三种观察方法的 90 个组合，实际使用 qwen3-vl-plus。跨分支的 32 个正例事件观测中，E0、E1、E2 的验证命中分别为 8、12、11。分母包含同题在两种检索条件下的重复测量。E2 比 E1 少用 40.3% 图像 tokens（44,612 对 74,720），调用次数从 60 增至 78。金额未取得账单。观察费用与建库另计，新增夹具文本建库确认 4 次描述调用。[正式分组结果](QWEN_RESULTS.md) · [原始记录](live.jsonl) · [逐题评分](live-metrics.jsonl)

BBB 的 visual、text 候选分别与 3/8、4/8 条人工标注有交集，E1 和 E2 在两个分支均未提供落入标注区间的阳性帧。E0 仅在 visual 分支命中 2/8。BBB 的 101 次观察中 80 次为 uncertain，含 38 次缺少可用的逐帧记录。短时事件夹具中，E1 和 E2 在两路候选上均只命中跨窗口事件，漏掉点事件和另一处短暂重复。两个负例在所有条件下均无阳性，结果均为证据不足。单次运行和小样本不足以支持 E2 的稳定优势。

## 实现与回归

新增 begin_exploration、subdivide_interval、observe_interval 三个独立 MCP 操作。Deep Agents 通过已有工具绑定按需调用。视觉、文本和 RRF 检索均可单独作为候选输入。默认帧数、采样间隔、局部窗口、最大调用及状态字段见[接口与审计](INTERFACES.md)。唯一涉及 Controller 的兼容调整为更新提示词，使已有面板检索及新按需入口均可被选择。

32 项 Phase 1/2 和采样回归通过，包含片段建库失败恢复、独立分支、RRF、实际片段时间、MCP 重连与预算覆盖。新增 4 项通过，覆盖真实源解码、跨视频候选拒绝、观察去重、局部细化约束、预算耗尽、原生回退不确定性，以及通过真实 stdio 打开任务并观察无帧区间。[既有回归](regression.log) · [新增验证](tests.log)

## 候选覆盖

按 Phase 3 冻结的“有交集”规则，分母为正例标注事件数，含分离的重复事件。下表不能与 Phase 2 的 IoU≥0.5 查询级 Recall 直接比较。

| 数据 | Visual Recall@2 | Text Recall@2 | 来源 |
|---|---:|---:|---|
| Phase 2 合成 | 5/5 | 5/5 | 重放同一输入上已有两路排名 |
| BBB | 3/8 | 4/8 | 重放八条人工标注题的历史排名 |
| 新增短时、重复与跨窗口夹具 | 3/3 | 未测 | 本地 CLIP 视觉单路，两候选覆盖全片 |

新增夹具冷建视觉段索引 20.621 秒，热建 0.020 秒，两次 caption 调用均为 0。逐题检索时间记录在 branch.seconds。Phase 2 重放沿用归档索引及查询结果，本次未重新计量其建库或远程文本查询。历史冷建、续建与热建成本已在[Phase 2 报告](../phase2/REPORT.md)分列。

## 本地 E0/E1/E2 诊断

固定候选和方法预算，对可以用像素直接判定的合成子集执行独立诊断。使用蓝、绿、白色目标及单色夹具中的红色负例。像素验证器只存在于评估脚本。共六个题目与分支组合，其中蓝方块、绿方块各在 visual 和 text 排名上执行。下表汇总含重复题目的分支观测，不对应六个独立视频。

| 离线指标 | E0 | E1 | E2 |
|---|---:|---:|---:|
| Verified Evidence Recall（命中事件/总数） | 6/9 | 7/9 | 7/9 |
| 持续事件平均 tIoU，漏检计 0 | 0.015 | 0.771 | 0.771 |
| 匹配区间的平均首尾误差（秒） | 4.900 | 0.071 | 0.071 |
| Evidence Precision（已报阳性帧） | 1.00 | 1.00 | 1.00 |
| 负例 FPR（单题） | 0/1 | 0/1 | 0/1 |
| 送入本地验证器的总帧数 | 12 | 48 | 40 |
| 本地验证批次 | 12 | 12 | 20 |
| 单个题目与分支组合在线观察墙钟中位数（秒，排除建库、检索） | 0.039 | 0.086 | 0.088 |
| 相同配置重复观察率 | 0 | 0 | 0 |
| 真实 VLM 调用 / 视觉 tokens | 0 / 0 | 0 / 0 | 0 / 0 |

E1 与 E2 均采到跨分段事件，但两种方法都错过了 2.8 秒单帧目标及后续短暂重复。点事件定位误差无匹配值。不同配置下重新采到同一 PTS 可能增加实际送入验证器的帧数。归档原始记录区分已检查画面的排除、无阳性帧以及证据不足。BBB 自然场景、动作语义、原生片段判读及模型输出格式可靠性均不能从像素夹具推断。E2 没有表现出稳定的定位收益，保留固定采样与直接观察。

## 复现

从仓库根目录使用安装了 av、faiss、CLIP 和项目依赖的 Python 解释器。选择新的 JSONL 路径；脚本独占创建以保护已有测量。

```sh
sha256sum -c docs/phase3/freeze.sha256
export VIDEOAGENT_OUTPUT_DIR=outputs/phase2_eval
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m evaluation.phase3_offline outputs/phase3-offline-repeat.jsonl
python -m unittest -v tests.test_phase3_exploration
```

离线复现使用原始 Phase 2 记录和本地权重。在线实验入口为 `python -m evaluation.phase3_exploration outputs/phase3-live-repeat.jsonl`，评分入口为 `python -m evaluation.phase3_metrics outputs/phase3-live-repeat.jsonl`。在线版本会向配置的视觉及文本服务发送输入；额外夹具的文本条件需先生成两段 caption。正式汇总可用 `python -m evaluation.phase3_live_report docs/phase3/live.jsonl` 重建。任务状态是本地 JSON，文件锁适用于单机。完整状态随观察返回，大任务引用压缩留待后续独立评审。

[运行前协议](protocol.md) · [冷建与首次诊断](local.jsonl) · [最终逐题原始记录](local-final.jsonl)
