
import os
import json
import time

from pathlib import Path

import faiss
import numpy as np

from dotenv import load_dotenv
from models.text_encoder import TextEncoder

from config.tool_profiles import (
    TOOL_PROFILES,
    TOOL_DEPENDENCIES
)

load_dotenv(override=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ToolRetriever:

    def __init__(self, tools):

        start = time.perf_counter()

        if not tools:
            raise ValueError("工具列表不能为空")

        self.tools = tools

        self.tool_map = {
            tool.name: tool
            for tool in tools
        }

        if len(self.tool_map) != len(tools):
            raise ValueError("存在重复工具名称")

        self.names = list(self.tool_map.keys())

        self.encoder = TextEncoder()

        documents = [
            self.build_document(tool)
            for tool in tools
        ]

        embeddings = self.encode(documents)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(embeddings)

        print(
            f"[Tool Retriever] Indexed "
            f"{self.index.ntotal} tools"
        )

        print(
            f"[Embedding Dimension] {dimension}"
        )

        print(
            f"[Initialization Latency] "
            f"{time.perf_counter() - start:.3f}s"
        )

    def build_document(self, tool):

        profile = TOOL_PROFILES.get(
            tool.name, ""
        )

        schema = json.dumps(
            tool.args,
            ensure_ascii=False
        )

        return (
            f"Tool name: {tool.name}\n"
            f"Description: {tool.description}\n"
            f"Usage: {profile}\n"
            f"Parameters: {schema}"
        )

    def encode(self, texts):

        return self.encoder.encode(texts)

    def expand_dependencies(self, names):

        selected = list(dict.fromkeys(names))

        visited = set(selected)

        cursor = 0

        while cursor < len(selected):

            name = selected[cursor]

            for dependency in (
                TOOL_DEPENDENCIES.get(name, [])
            ):

                if (
                    dependency in self.tool_map
                    and dependency not in visited
                ):

                    selected.append(dependency)

                    visited.add(dependency)

            cursor += 1

        return selected

    def retrieve(
        self,
        query,
        top_k=2,
        expand=True,
        exclude_names=None
    ):

        start = time.perf_counter()

        if not query.strip():
            raise ValueError("工具检索查询不能为空")

        embedding = self.encode([query])

        k = min(
            max(1, int(top_k)),
            len(self.tools)
        )

        scores, indices = self.index.search(
            embedding,
            len(self.tools)
        )

        excluded = set(exclude_names or [])

        ranked = []

        for score, idx in zip(
            scores[0], indices[0]
        ):

            if idx < 0:
                continue

            name = self.names[int(idx)]

            if name in excluded:
                continue

            ranked.append({
                "name": name,
                "similarity": round(float(score), 4)
            })

            if len(ranked) >= k:
                break

        names = [
            item["name"]
            for item in ranked
        ]

        if expand:
            names = self.expand_dependencies(
                names
            )

        selected_tools = [
            self.tool_map[name]
            for name in names
        ]

        elapsed = (
            time.perf_counter() - start
        )

        print(f"\n[Tool Retrieval Query] {query}")
        print(f"[Top-K Tools] {ranked}")
        print(f"[Expanded Tools] {names}")
        print(f"[Retrieval Latency] {elapsed:.3f}s")

        return selected_tools
