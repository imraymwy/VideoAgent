# Big Buck Bunny 采样对照实验

本地视频 38,074 帧，60 FPS。每组向下游提供 6 帧，技术验证的 VQA 预算为 0，实际 VQA 调用和生成模型 token 均为 0。CLIP 文本编码不计入生成模型账单。未调用 Controller。单次 CPU 测量，不估计误差区间。

|组别|候选时间覆盖|视觉冗余|完全重复|采样耗时（秒）|含建索引（秒）|
|---|---:|---:|---:|---:|---:|
|A 全片均匀|6/6|1/6|1/6|24.69|24.69|
|B 双 Query 语义检索|5/6|1/6|1/6|0.10|58.40|
|C 混合补采|3/6|1/6|0/6|12.31|70.60|
|D 人工关键帧|缺测|缺测|缺测|缺测|缺测|

B、C 共用全片均匀抽取的 18 帧索引。查询为 “an outdoor landscape” 与 “a close-up of movement”。B 取合并排序前 6 帧。C 使用 0.35 的 MMR 权重选 3 帧，在首选附近补 1 帧，再按全片缩略图变化补 2 帧。各阶段排除已选源帧号。两组使用索引时模型已加载，含索引列向两组分别计入共同的 58.30 秒建库时间。

时间覆盖为输出帧命中的全片六等分时间箱比例。按时间顺序，与任一更早候选的 48×32 BGR 缩略图平均绝对像素差小于 8，即计为视觉冗余。完全重复按 JPEG 字节哈希计算。A 的首尾样本虽然跨越全片，却贡献了一个完全重复项。C 的帧集中于三个时间箱，消除了完全重复，缩略图冗余率仍与 A、B 相同。这次结果不足以判定长视频剧情偏差来源。

未获得独立的人审证据窗口或答案评分，本轮关键证据覆盖率、答案准确率均缺测。独立评分脚本仅在实验结束后读取人工参考。D 仅接受人工时间戳文件，A–C 的运行不读取该文件。

结果保存在 `evaluation/runs/sampling-v13-retry/{A,B,C,D}.json`，`calls.json` 保存操作输入、返回值和耗时，索引 ID 对应 `outputs/indexes/<index_id>/metadata.json`。第一轮使用 24 帧索引，进程在混合补采期间以 137 退出，部分记录在 `evaluation/runs/sampling-v13`，表中的数据全部来自完整的 18 帧轮次。

复现命令（输出目录须为新目录）：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2 OPENCV_FFMPEG_THREADS=1 \
python -m evaluation.sampling_comparison big_buck_bunny.mp4 evaluation/runs/sampling-repeat \
  --candidates 18 --query 'an outdoor landscape' --query 'a close-up of movement'
```
