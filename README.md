# VideoAgent v2.0

VideoAgent 是面向视频理解的多模态 Agent。CLI（main_dynamic.py）和 FastAPI 使用 LangChain Deep Agents SDK，直接注册 MCP 服务发现的视频工具。SDK 提供规划、子代理和会话检查点。MCP Owner Task 通过 stdio 管理同一后端容器中的视觉子进程。YOLO、CLIP 和 FAISS 在 CPU 上运行，语言和视觉问答通过 DashScope 的 OpenAI 兼容接口调用。

## Docker 部署

浏览器 → Nginx（React 静态文件、REST、SSE）→ FastAPI 单 worker → MCP 视觉子进程。SessionStore 与 checkpoint 使用两个 SQLite 文件。部署使用一个 backend 实例。当前没有完整认证和资源所有权校验，只在本机 loopback 提供服务。

1. 使用支持 Linux 容器和 Compose v2 的 Docker Desktop（Windows 可用 WSL2）或标准 Linux Docker 主机。镜像构建需要网络。请为首次 CPU 依赖构建预留磁盘和内存；本项目尚无容器峰值实测。
2. 将本版源码（含根目录部署文件、两份 Docker 依赖清单、frontend 源码、package-lock.json 与部署配置）放在同一目录。跳过 node_modules、.venv 和已有 dist。Windows 可在 PowerShell 进入项目目录执行下列 Docker 命令。
3. 仅在缺少 .env 时，从 .env.example 创建本地配置。PowerShell 可用 `if (!(Test-Path .env)) { Copy-Item .env.example .env }`，Linux 可用 `cp -n .env.example .env`。设置自己的 DASHSCOPE_API_KEY、账户适用的 DASHSCOPE_BASE_URL 和模型名。密钥只进入 backend 的运行环境。避免分享完整的 compose config 输出。
4. 准备 data/database、data/videos、outputs、weights 目录。将 weights/yolo11n.pt 和完整的 weights/clip/ 放在原相对路径；测试视频可放 data/videos/test.mp4。当前 BM25 工具检索无需 tool_encoder 权重。权重只读挂载，模型库临时缓存使用 /tmp。
5. Linux 上用有权限的普通账户创建数据目录，在 .env 中将 APP_UID、APP_GID 设为该账户的数值 UID/GID（用 id -u、id -g 查看）。确保它可遍历并写入 data、outputs 和已有 SQLite 文件，可读取 weights。首次部署先创建目录以免 Docker 自动创建 root 所有的目录。Windows 检查 Docker Desktop 文件共享和 WSL 路径的权限。默认容器 UID/GID 为 10001。

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs -f backend
docker compose logs -f frontend
docker compose restart backend
docker compose down
```

打开 http://127.0.0.1:8080 。VIDEOAGENT_PORT 可更换宿主端口。后端仅在 Compose 网络中提供 8000 端口。Nginx 原样传递 /api/ 和 /health 路径，SPA 刷新回退到 index.html。POST /api/chat/stream 使用 HTTP/1.1，禁用代理缓冲、缓存和压缩，读写超时 600 秒；空闲时服务端每 10 秒发送 heartbeat 注释。上传代理上限 202 MiB，后端文件上限 200 MiB。

## 数据与故障诊断

| 宿主目录 | 用途 |
|---|---|
| data/database/ | sessions.db、checkpoints.db 及 WAL/SHM |
| data/videos/ | 上传或手工同步的 MP4 |
| outputs/ | 帧、检测 JSON、轨迹、索引、裁剪图与 traces |
| weights/ | 本地模型 |

迁移历史数据前停止所有使用该库的服务，再复制整个 data/database/ 和匹配的 outputs/、data/videos/。需要在线迁移时，对 SQLite 使用一致性备份，并协调两个库的业务写入。保留目录结构和 artifact 相对路径。普通 compose down 保留宿主目录。

- 遇到 SQLite readonly 或 unable to open database，检查数据库目录及已有 DB、WAL 文件的所有者和写权限。
- 看到 502，先看 backend 启动日志，再检查 frontend 是否和 backend 在同一个 Compose 项目。backend 被单独重建且 IP 改变时重启 frontend 以刷新 Nginx 的 upstream 地址。
- /health/live 检查服务响应；/health/ready 检查存储和 MCP，失败返回 503。/health 仍提供原有诊断。短暂 stdio 故障由 Owner Task 恢复，只读调用按现有规则重试，执行结果不确定的写操作避免重复执行。Docker 的 unhealthy 状态本身不会触发重启。
- 模型加载失败时检查权重文件、路径大小写和 CPU wheel。云端 401 时检查 backend 的运行时配置，修改 .env 后用 docker compose up -d 重新创建服务。
- 部署验证、隔离故障测试和实际验收结果见 [v2.0 部署报告](docs/v2.0_Deployment_Report.md)。

## 项目路线

Stage 1 · Agent Application

完成当前版本
Agent Core / MCP / RAG / Context

FastAPI / SSE / SQLite

React Web Application

Docker + Nginx Deployment

目标：完整的、可运行的 Agent 产品

Stage 2 · Reliable Agent System
MCP Connection Management

Agent Run Lifecycle & Task Recovery

Agent Evaluation & Regression Testing

LangSmith / Structured Tracing

目标：具备可靠性与可维护性的 Agent 系统

Stage 3 · Advanced Agent Harness
Long-video Analysis Benchmark

Plan-and-Execute / Replanning

Parallel Tool Orchestration

Context Compaction & Memory Retrieval

Dynamic Skill Loading

目标：具有实际复杂任务执行能力的 Agent

1. 面向长视频的动态任务规划与证据驱动执行
Planner、Executor、Replanner、任务依赖、视觉证据验证。体现 Agent 核心智能与复杂任务解决能力。




2. 可恢复的 Agent Runtime
Run 生命周期、Checkpoint 恢复、MCP 重连、异步任务管理。体现 Agent 后端工程与系统设计能力。




3. Agent Evaluation & Observability
自动化任务评测、执行轨迹分析、失败归因、回归测试。体现真正能够持续迭代和优化 Agent 的能力。
## Stage 2.1 Agent Evaluation

在仓库根目录运行。数据集、规则和参考答案位于 evaluation/，测试复用既有 videoagent Python 环境。Dry run 不调用云服务。

```bash
python scripts/run_eval.py --dataset evaluation/datasets/smoke.jsonl --dry-run
python scripts/run_eval.py --mode mock --run-id mock_example
python scripts/run_eval.py --mode offline --source evaluation/runs/mock_example/traces --run-id replay_example
python scripts/compare_eval.py --baseline replay_example --candidate replay_example
PYTHONPATH=. python -m unittest tests.test_eval_framework tests.test_eval_integration tests.test_mcp_recovery
```

结果保存在 evaluation/runs/。Mock 模式的固定回答用于检查评分是否能发现失败。真实 smoke 会向配置的模型服务发送查询和必要工具证据，并可能产生费用。本轮执行状态、真实历史 trace 的回放结果及各指标分母见 [Stage 2.1 评估报告](docs/v2.1_Agent_Evaluation_Report.md)。

## Durable Agent Runtime

`POST /api/runs` 接收 `{"session_id":"…","message":"…"}`，返回 HTTP 202 和 `run_id`。
客户端为每次提交生成一个 `Idempotency-Key` 请求头，网络重试时复用它。同一会话中用同一键提交不同内容会返回 409。

| 操作 | 接口 |
| --- | --- |
| 查询状态 | `GET /api/runs/{run_id}` |
| 查看会话的任务 | `GET /api/sessions/{session_id}/runs` |
| 订阅或回放执行事件 | `GET /api/runs/{run_id}/events` |
| 停止任务 | `POST /api/runs/{run_id}/cancel` |

事件序号随 SSE 的 `id` 字段发送。浏览器 EventSource 自动通过 `Last-Event-ID` 续订，其他客户端可传 `?after=<已处理序号>`。收到 `done` 后关闭订阅。旧的 `/api/chat` 和 `/api/chat/stream` 共用相同的 run 队列。

部署使用一个 Uvicorn worker，任务按提交顺序串行执行。持久化整个 `data/database/` 目录，其中包含会话、run 事件和 LangGraph checkpoint。重启后自动接管排队和运行中的任务。若中断时 checkpoint 指向待执行的工具节点，其外部效果可能已发生，worker 将该 run 标记为失败并保留事件。停止任务会取消 Agent 的后续步骤，已经发给 MCP 的工具调用可能继续完成。
