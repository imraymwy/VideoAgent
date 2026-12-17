# Phase 1 · Video Understanding Foundation · 2026-12-16

**技术建议 LIMITED-GO，待人工验收。** qwen3-vl-plus 的 OpenAI 兼容端点接受了本地编码的连续 MP4。可用于有明确区间的短片段；保留带源时间的多帧 QA。当前样本不能支持长片质量、精准事件定位或全局替代结论。

## 接口、预算与兼容

- 新 MCP 工具 extract_video_clip(video_path,start_seconds,end_seconds) 将源区间 [start,end) 重编码为静音 MP4，保留解码帧之间的时间差，返回实际首帧、末帧源时间、文件与字节数。片段相对时间 0 对应实际首帧。测试请求 1.013 秒，25 fps 源视频首帧为 1.04 秒。截断、超限及空区间不能生成可用证据。
- video_question_answer(video_path,start_seconds,end_seconds,question) 独立接收源视频和有界区间，发送 video_url Base64 MP4；返回源区间、证据引用、模型、请求 ID、usage、耗时和观察状态。程序只给观察绑定整个片段，答案中模型自行估计的秒数没有独立定位背书。
- 当前业务配置默认最长边 960 像素、片段最多 30 秒、编码前最多 6,500,000 字节。保留图像 QA 的八图与每张 5 MiB 输入上限。同一最长边预算用于图像、拼图及原生片段。Base64 会增加传输大小。
- 请求短于 2 秒或服务端以输入类 HTTP 错误拒绝视频时，返回 partial 和显式回退说明。Controller 可在原区间调用 extract_frames，再将实际图像路径和时间交给 visual_question_answer；其他服务异常沿 MCP 错误路径返回。此处不自动叠加第二次模型消费。
- visual_question_answer 的三个必填参数与 Phase 0 一致。旧版仅给 video_path 的调用按任务分别迁往 retrieve_video_frames + 图像 QA 或新片段 QA。当前图像接口没有隐式全局搜索。
- Deep 入口在已收到模型用量的业务返回中补记 expert 事件、调用 ID、产物与耗时。原生视频 video_tokens 与图像 image_tokens 独立累计，两者均为 prompt_tokens 子集。缺失 usage 的 API 异常仍可能只有工具错误事件；完整失败请求和账单核对留待 Runtime 阶段。

## API 能力边界

供应商列出 Qwen3-VL-Plus 视频文件时长 2 秒至 1 小时，Base64 编码后小于 10 MB，另支持公网 URL。兼容接口允许配置 fps；本次使用服务端默认采样，未得到服务端采样帧清单。实测范围为 4 秒、320×240、无音频的 MP4、Base64、默认 fps。没有测试服务端最大值、其他编码或 URL 方式。[视频输入文档](https://www.alibabacloud.com/help/en/model-studio/vision/)；[兼容接口文档](https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions)

## 三路真实模型对照

同一确定性合成场景、同一问题与模型，连续三次，temperature 0.1。黑背景，一个圆形匀速向右，第 20/40 帧由红变蓝，源时刻 2.0 秒。四帧路径观察 0、1、2、3 秒；拼图以相同四帧组成 2×2 标时面板；原生路径输入整个 4 秒视频。图像路径要求逐帧 JSON，原生路径要求片段观察，故延迟和输出长度也反映接口差异。原生耗时含片段编码，图像路径不含预先构造夹具时间。未计入 Controller 延迟或金额。

| 模式，均成功应答 3/3 | wall time 中位数 | 输入 / 输出 tokens 中位数 | 视觉 tokens 中位数 | 对照生成真值的判读 |
|---|---:|---:|---:|---|
| 原生视频 | 4.37 s | 395 / 126 | 322 | 3/3 答出黑背景、右移及红→蓝；首轮又推断 0.4 秒开始变色，源帧不支持。 |
| 四帧 QA | 9.35 s | 697 / 431 | 328 | 3/3 答出主体、方向与顺序；第二轮把变化定位在 1.5 秒。四帧最多证明 1 秒仍红、2 秒已蓝。 |
| Contact Sheet QA | 9.55 s | 629 / 395 | 302 | 3/3 识别颜色顺序及右移；两次断言上下是不同主体，一次保留两种可能。全局主体一致性未可靠恢复。 |

这是一个可逐帧核验的受控任务，覆盖属性、运动、时间顺序及片段整体概述。三个观察不是三个独立视频；无通用准确率或成本优势结论。为保持可比性，本实验使用同一图像 QA 比较拼图与四帧，未把候选面板检索当作最终回答。Phase 0 中长片的人工时间标注仍待签署。[逐次回答与计量](comparison.jsonl) · [确定性重建的源视频](sequence.mp4) · [拼图](sheet.jpg)

## 验证与复现

- `python -m unittest -v tests.test_video_qa tests.test_video_overview tests.test_resource_tracker tests.test_frame_handoff`，13 项通过。含真实解码首末时间、失败清理、短片回退、新旧 MCP Schema 和视觉 tokens 子集计数。[日志](tests.log)
- `python -m tests.test_vlm`，现有双帧用例在线返回两项可按 frame_id 对应的观察及 usage。[原始响应](image-regression.json)
- `python -m evaluation.phase1_visual` 可重建合成输入并运行三轮对照；会覆盖本目录同名评估产物并调用配置的 API，请在独立工作副本复现。初次实验的源路径为临时目录，归档源视频和图像按同一生成器重建，原生裁剪产物留在 outputs/clips。历史 Trace 保留原始路径。
- 基线与配置参见 docs/phase0 和 .env.example。新增两个业务工具，不变更检索、采样策略、Deep Agents 框架或视频专用规则。Phase 2 待明确批准。
