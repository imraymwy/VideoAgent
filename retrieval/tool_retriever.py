"""Search the registered tool schemas using BM25, without loading a model."""

import math
import re
from collections import Counter


def _terms(text):
    for token in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.casefold()):
        if token.isascii() or len(token) == 1:
            yield token
        else:
            # Index overlapping Chinese bigrams without a segmentation dictionary.
            yield from (token[i:i + 2] for i in range(len(token) - 1))


def _schema_text(schema):
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key == "properties":
                yield from value.keys()
            if key in {"description", "title"} and isinstance(value, str):
                yield value
            yield from _schema_text(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from _schema_text(item)


class ToolRetriever:
    def __init__(self, tools):
        self.documents = []
        self.frequency = Counter()
        names = set()
        for tool in tools:
            if tool.name in names:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            names.add(tool.name)
            fields = [tool.name, tool.description or "", *tool.args]
            fields.extend(_schema_text(tool.args))
            terms = Counter(_terms(" ".join(fields)))
            self.documents.append((tool, terms, sum(terms.values())))
            self.frequency.update(terms.keys())
        self.average_length = sum(doc[2] for doc in self.documents) / max(len(names), 1)

    def retrieve(self, query, top_k=2):
        query = query.strip().casefold()
        tokens = set(_terms(query))
        ranked = []
        for tool, terms, length in self.documents:
            score = 0.0
            for token in tokens.intersection(terms):
                df = self.frequency[token]
                idf = math.log1p((len(self.documents) - df + 0.5) / (df + 0.5))
                norm = 1.2 * (0.25 + 0.75 * length / self.average_length)
                score += idf * terms[token] * 2.2 / (terms[token] + norm)
            exact = tool.name.casefold() == query
            if score or exact:
                ranked.append((exact, score, tool))
        ranked.sort(key=lambda match: (match[0], match[1]), reverse=True)
        return [tool for _, _, tool in ranked[:max(0, top_k)]]
