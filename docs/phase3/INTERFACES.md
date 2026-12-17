# Phase 3 接口、配置与审计

| 既有入口 | 适用能力及复用方式 |
|---|---|
| extract_frames | 支持半开区间，uniform 保留两端，budget_full 同时约束密度和总帧数。interval 在预算较小时可能只覆盖前缀。索引用 budget_full。 |
| FrameSampler | semantic 调用已有帧检索；change_aware 对低分辨率探针做差；local_dense 支持中心、半径、采样率与排除序号。上述帧时钟使用 index/fps。 |
| extract_frame_at_timestamp | 最近名义帧及 JPEG，源 index/fps 与请求时间分别返回。 |
| extract_video_clip / video_question_answer | 解码源 PTS，已有静音片段裁剪和有界原生 QA；返回整段首末实际源帧。短段或服务拒绝视频可显式更换观察方式。 |
| retrieve_video_frames / search_video | 前者提供面板候选，后者支持持久化 CLIP 帧索引及时间范围、去重。 |
| search_segments | 复用 visual、text、hybrid 原排名；Phase 2 缓存、索引发布和断点续建逻辑继续负责检索。 |
| visual_question_answer | 使用原接口的单图及多帧模式；标签来自逐帧回答，时间和产物由程序绑定。 |

## MCP

1. 按需运行 build_segment_index，指定 mode=visual，或选择已建索引。search_segments 返回的每个完整响应作为 branches 的一项传给 begin_exploration(video_path, query, branches, max_frames=32, max_calls=8)。branches 可为空，以便直接观察全局。查询应与各分支请求一致；Phase 2 返回值不回显 query，由调用方保持关联。等起止窗口合并，重叠但边界不同的窗口保留，原始 rank/score 按来源独立存储。
2. observe_interval(task_id,start,end,interval=1,frames=4,mode="frames",refine=false) 每次执行一次有界观察。全局使用 [0,duration)，段级使用候选边界，单图证据设 frames=1，连续片段使用 mode="native"。图像预算每次 1–8 张；全任务 1–600 张、1–100 次视觉操作。native 消耗调用预算，沿用 Phase 1 时长/字节约束，供应商内部抽帧数未知。
3. subdivide_interval(start,end,count=2) 返回相邻半开区间。需要进一步定位时，从已有阳性帧选择子段，再调用 observe_interval，提高帧密度并设置 refine=true。已登记候选须均经过首轮观察，局部段须落入相关父段。Controller 可选择多个子段、切换候选或结束。
4. 每个采样请求复用 plan_frame_indices 的 budget_full 规划，在源流时间基上 seek 并读取可解码 PTS。证据记录 pts 和相对首时间基准的秒数，按视频身份和 PTS 缓存 JPEG。无源帧时保留 uncertain。局部密集区间仍可能错过非常短的事件。原生视频仅支持片段级引用。

## 任务状态

每次 begin 新建独立 task_id，存入 VIDEOAGENT_OUTPUT_DIR/exploration。video_id 与 Phase 2 一致，为相对路径和内容 SHA-256 的组合摘要。每次访问核对源身份；文件锁串行化同任务写入。query、candidate_intervals、explored_intervals、relevant_intervals、rejected_intervals、uncertain_intervals、evidence_refs 可供未来任务记忆读取。每条观察记录 config、源区间、samples、逐项 evidence、模型、request_id、usage、耗时。sampled_frames 为送往图像 QA 的张数（重复输入计费时重复计数），visual_calls 为视觉操作尝试，elapsed_seconds 为观察阶段累计时间。相同任务与条件复用观察；新任务隔离，模型、密度、区间变化允许重看。进程在已预留调用后终止时返回 partial，保留未知请求状态。

relevant 表示在当前条件下至少一项直接支持；完整排除所观察画面时记 rejected；覆盖不足、回答格式错误或观察失败记 uncertain。应读取逐项证据；相关父窗口的首尾不构成事件起止。源帧证据按视频、任务、模型、配置和请求溯源。

工程参考包括按问题逐层细化、跨候选探索和按需观察。当前采用时间细分。[VideoTree](https://arxiv.org/abs/2405.19209) · [VCA](https://arxiv.org/abs/2412.10471) · [VideoARM](https://arxiv.org/abs/2512.12360)
