# Phase 2 · Multimodal Video RAG 验收报告

当前执行记录采用冻结的窗口、标注和查询。BBB 首次建库中断时，300 帧 CLIP 索引及 6/64 条片段描述已保存；本次从第七段续建。首次进程在提交建库汇总前结束，其耗时和六次成功描述对应的精确 tokens 缺失。BBB 续建计时与真正的冷启动分开报告；合成视频有完整冷、热两次记录。

## 接口与复现

现有帧级 build_video_index/search_video 和 Phase 1 工具继续使用。新增 MCP build_segment_index/search_segments；完整签名、候选字段、时间映射、缓存键、回退和 RRF 公式见[接口与审计](INTERFACES.md)。[运行前协议](protocol.md)冻结了每个视频的题目、段匹配规则、负例和排序参数。阶段没有变更 Controller、Phase 1 视觉算法或采样策略。

在仓库根目录、项目 Python 环境中运行以下命令，使用独立输出目录。需本地 CLIP 权重和可调用的 Caption/Embedding 服务。为了保护已有结果，报告目录中同名数据文件必须尚不存在。

```sh
export VIDEOAGENT_OUTPUT_DIR=outputs/phase2_reproduction
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m evaluation.phase2_retrieval synthetic --report-dir outputs/phase2_reproduction/report
python -m evaluation.phase2_retrieval bbb --report-dir outputs/phase2_reproduction/report
python -m evaluation.phase2_summary outputs/phase2_reproduction/report/{synthetic,bbb}.jsonl
```

## 合成视频（四条正例，一条单列负例）

| 分支 | Recall@1 / @3 / @5 | MRR | 平均 Top‑1 tIoU | 查询中位数，秒 |
|---|---|---:|---:|---:|
| B1 视觉 | 0.75 / 1 / 1 | 0.875 | 0.75 | 0.602 |
| B2 文本 | 1 / 1 / 1 | 1 | 1 | 0.995 |
| B3 RRF | 0.75 / 1 / 1 | 0.875 | 0.75 | 1.409 |

B1 把静止红圆排在右移红圆之前，B3 保留了这次错序。蓝方形在两个分离区间出现，三路的前两名均覆盖两个区间。负例“白马过河”在三路均返回五个候选；首选时间分别为 10–20、20–30、10–20 秒，得分分别为 0.2135、0.3768、0.0320。这些值分别属于各自的排序尺度。演示候选需要回读验证，不能当作存在性判断。

合成冷建 95.502 秒，6 个窗口调用原生 QA 共 6 次，确认文本输入 468、视频输入 4,812、输出 190 tokens；建库 Embedding 118 tokens。热建 0.205 秒，零次描述调用。索引文件 91,347 字节，另存帧和剪辑。五次查询的 Embedding 合计 B2、B3 各 31 tokens，B1 使用本地 CLIP。三个分支均未调用 Controller LLM。[逐题原始记录](synthetic.jsonl)

另用原 retrieve_video_frames 在全部五道合成题上做补充定位诊断：四条正例的首命中位次依次为 1、3、1、1，负例未选中面板。该入口逐题扫描且调用 VLM，与持久化检索的成本结构不同。它独立于三路正式比较。[面板和原始响应](synthetic-panels.jsonl)

## 回归与适用边界

- 现有真实 stdio 接口、元信息查询、检测产物和旧帧级 traffic 检索均已复测。工具发现测试用所需名称替代早期硬编码的工具数量。[stdio](stdio.log) · [旧帧检索](legacy-retrieval.log)
- 测试覆盖固定尾段、同文件大小/mtime 的内容变更、跨视频隔离、Embedding 及 Prompt 失效、失败批次续建、独立分支与 RRF 排名、Native 到多帧的回退。既有回归含 Phase 0/1 帧交接、usage、QA Schema、解码时间与 MCP 重连。[最终 25 项回归](final-regression.log) · [片段专项](segment-tests.log) · [真实片段 MCP](segment-stdio.log)
- 查询耗时包括源文件校验、检索及候选组装；同进程实测，不含每次 MCP worker 冷启动。索引大小排除模型权重及图像/视频文件。运行于 0.5 CPU 配额；首次两个数据集的冷建曾并行，绝对耗时不宜跨机器比较。费用未取得账单，报告实际用量。

## BBB 正式结果（八条用户提供的检索区间）

| 分支 | Recall@1 | Recall@3 | Recall@5 | MRR | 平均 Top‑1 tIoU | 查询中位数（秒） |
|---|---:|---:|---:|---:|---:|---:|
| visual | 0.375 | 0.500 | 0.625 | 0.475 | 0.204 | 1.439 |
| text | 0.250 | 0.375 | 0.375 | 0.392 | 0.224 | 1.469 |
| hybrid | 0.375 | 0.500 | 0.500 | 0.492 | 0.255 | 1.806 |

| 题目 | 视觉首命中位次 | 文本首命中位次 | RRF 首命中位次 |
|---|---:|---:|---:|
| Q01 | 3 | 1 | 1 |
| Q02 | 14 | 6 | 7 |
| Q03 | 20 | 1 | 6 |
| Q04 | 1 | 8 | 3 |
| Q05 | 7 | 2 | 1 |
| Q06 | 1 | 7 | 1 |
| Q07 | 1 | 11 | 6 |
| Q08 | 5 | 9 | 8 |

完成 64 个窗口。首次已保存 6 段；续建耗时 3084.19 秒，共 60 次描述尝试。已上报 Caption 输入 306986 tokens（文本 5428、视频 293366，图像 8192），输出 7648。建库 Embedding 共 5969 tokens。冷建与续建合计耗时及总模型用量为 unknown，以上是续建实测小计。热建 2.10 秒，视觉缓存命中，零次描述调用。索引占 966,943 字节（含清单等辅助文件，排除媒体）。八次在线 query 的 Embedding tokens 为文本 99、联合 99；视觉分支不调用远端 Embedding。费用未取得账单。原始记录的 cold 字段为脚本的首次调用标签；本次该行是断点续建。[原始结果](resumed/bbb.jsonl) · [分项汇总](summary.json)

## 技术验收建议

**LIMITED-GO，待人工验收。** 三种模式均能独立检索，热建复用成功描述，各模式返回可回读的候选时间段。保留视觉和文本单路，RRF 作为可选组合；当前两段素材和少量正例不足以确认稳定的通用收益。负例的排序分数不能判断目标存在；固定窗边界与稀疏视觉采样会影响短事件定位。首次 BBB 中断留下成本记录缺口，今后以逐段调用日志核对。Phase 3 仍待单独批准。
