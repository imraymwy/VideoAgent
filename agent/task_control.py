"""Resolve local video references and recognize narrow metadata requests."""
import re
from pathlib import Path

from tools.path_utils import VIDEO_ROOT, PROJECT_ROOT

EXT = r"\.(?:mp4|mov|avi|mkv|webm)"
REFERENCE = re.compile(r"""(?:[^\s"'，。？！,?!]+[ ]+)*[^\s"'，。？！,?!]+""" + EXT, re.I)
SHORT_NUMERIC_FORMAT = re.compile(r"(?:请)?(?:仅|只)(?:需)?(?:回答|输出|返回|给出)(?:数字|数值)(?:和单位|及单位|与单位)?[。.!！]?$")
FIELDS = {
    "duration_seconds": r"时长|多久|多长(?:时间)?|duration|how long",
    "fps": r"帧率|fps|frame rate",
    "resolution": r"分辨率|resolution",
    "frame_count": r"总帧数|多少帧|frame count|how many frames",
}


def metadata_fields(text):
    remainder = REFERENCE.sub("", SHORT_NUMERIC_FORMAT.sub("", text.strip())).lower()
    fields = []
    for field, pattern in FIELDS.items():
        if re.search(pattern, remainder):
            fields.append(field)
            remainder = re.sub(pattern, "", remainder)
    remainder = re.sub(r"这个|那个|刚才|视频|一共|总共|请问|查询|告诉我|重新|刷新|多少|以及|和|的|是|有|为|what|the|video|is|of|this|and|[\s？?，,。.!：:]", "", remainder)
    return fields if not remainder else []


def needs_plan(query):
    """Route multi-deliverable requests and work that spans events or stages."""
    return bool(re.search(
        r"交付项|分步骤|制定计划|分别|对比|比较|先.{1,100}(?:再|然后)|并(?:且|统计|说明|分析|描述|给出)"
        r"|逐(?:项|段|帧)|全片|全过程|时间线|因果|变化过程|深入分析|综合分析|总结.{0,8}(?:剧情|视频)"
        r"|\b(?:step.by.step|compare|timeline|throughout|both|and then|comprehensive)\b"
        r"|\band\s+(?:the\s+)?(?:duration|identify|compare|describe|explain|report|count)\b",
        query, re.I))


def resolve(text, active="", records=()):
    match = REFERENCE.search(text)
    if not match:
        name = active or (next(iter(records)) if len(records) == 1 else "")
        if not name:
            return "", ""
    else:
        name = re.sub(r"^(?:就是|文件名是|文件是)\s*", "", match.group().strip())
        # A prose prefix may precede a project-relative path containing spaces.
        rooted = re.search(r"(?:^|\s)(data/videos/.+)$", name)
        if rooted:
            name = rooted[1]
    path = Path(name)
    if path.parts[:2] == ("data", "videos"):
        path = PROJECT_ROOT / path
    target = (VIDEO_ROOT / path).resolve()
    if not target.is_relative_to(VIDEO_ROOT) or ".." in path.parts:
        return "", "请选择允许的视频目录中的文件。"
    if target.is_file():
        return str(target.relative_to(PROJECT_ROOT)), ""
    normalize = lambda s: re.sub(r"[ _]+", "_", s.casefold())
    candidates = []
    if target.parent.is_dir():
        for candidate in target.parent.iterdir():
            if normalize(candidate.name) == normalize(target.name) and candidate.resolve().is_relative_to(VIDEO_ROOT) and candidate.is_file():
                candidates.append(str(candidate.resolve().relative_to(PROJECT_ROOT)))
    if len(candidates) == 1:
        return candidates[0], ""
    return "", "请选择视频：" + "、".join(sorted(candidates)) if candidates else "找不到该视频，请提供文件名或路径。"


def version(path):
    stat = (PROJECT_ROOT / path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]

