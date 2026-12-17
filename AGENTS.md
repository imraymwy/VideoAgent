# VideoAgent Architecture Development Rules

## 1. Architecture First

`docs/ARCHITECTURE.md` is the single source of truth for the VideoAgent architecture.

All development, refactoring, bug fixes, and feature extensions must follow the approved architecture and development roadmap.

Do not introduce a new architecture or replace an existing framework without explicit approval.

## 2. Fixed Technology Stack

- Agent framework: LangChain Deep Agents.
- Tool integration: MCP.
- Visual understanding: Qwen3-VL.
- Video retrieval: CLIP, text embeddings, BM25, and FAISS.
- Vision experts: YOLO, ByteTrack, and OCR.
- Memory: hierarchical video memory, task memory, and session memory.
- Deployment: FastAPI, SSE, and Docker.

## 3. Separation of Responsibilities

Maintain clear boundaries between:

- Agent orchestration.
- Video understanding.
- Video retrieval.
- Adaptive video exploration.
- Vision expert tools.
- Memory management.
- Context engineering.
- Runtime and resource management.

Do not implement video processing algorithms inside the Agent Controller.

Do not hide complex agent-level planning and exploration workflows inside a single business tool.

## 4. General-purpose Design

Do not introduce dataset-specific, video-specific, character-specific, or question-specific rules.

Big Buck Bunny is a regression test video, not a design specification.

Do not hardcode character identities, event timestamps, plot descriptions, or expected answers.

When a test fails, identify the responsible architectural module and improve its general capability.

## 5. Evidence-grounded Reasoning

Distinguish retrieved candidates, visual observations, uncertain findings, and rejected hypotheses.

Retrieved captions and candidate cues must not be treated as verified facts.

All important video claims should be traceable to timestamped visual evidence whenever the task requires evidence.

Preserve uncertainty when available evidence is insufficient.

## 6. Long-horizon Execution

Reuse the native planning and task management capabilities of Deep Agents.

Maintain the original user objective, task progress, acquired evidence, unresolved questions, and resource usage.

Do not equate successful tool execution with successful task completion.

## 7. Memory and Context

Separate persistent memory from the active LLM context.

Use hierarchical video memory and structured task state.

Store large tool outputs and visual artifacts externally and load them only when necessary.

Context compression must preserve task objectives, progress, evidence references, and unresolved requirements.

## 8. Resource Management

Track Controller LLM tokens, VLM text tokens, visual tokens, tool latency, and API costs separately.

All expensive operations must respect the remaining task budget.

When the budget is insufficient, return the available evidence and explicitly identify unfinished requirements instead of silently timing out.

## 9. Incremental Development

Follow `docs/DEVELOPMENT_ROADMAP.md`.

Implement one development phase at a time.

Do not modify unrelated modules unless required by an approved interface change.

Preserve existing working capabilities and regression tests.

## 10. Evaluation and Acceptance

Every development phase must include:

- Clear implementation scope.
- Interface compatibility checks.
- Unit tests and integration tests.
- Regression tests.
- Quantitative evaluation.
- Known limitations.
- A documented acceptance decision.

Do not claim improvements without supporting evaluation results.

## 11. Architecture Change Control

Any proposed architectural change must document:

- The existing limitation.
- The affected modules.
- Supporting experimental evidence.
- Alternative solutions.
- Compatibility and migration impact.

Architectural changes require explicit approval before implementation.