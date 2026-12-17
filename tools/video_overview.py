"""Retrieve candidate frames from timestamped video contact sheets."""
import math
from uuid import uuid4

import av
import cv2
import numpy as np

from models.vlm import VLMClient
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, resolve_video_path


def inspect_window(video_path, question, start_seconds=0.0, end_seconds=None):
    source = resolve_video_path(video_path)
    images, sheets = [], []
    out = OUTPUT_ROOT / "frames" / f"{source.stem}_{uuid4().hex[:8]}"
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else container.duration / av.time_base)
        end = duration if end_seconds is None or end_seconds == round(duration, 2) else end_seconds
        if not (math.isfinite(end) and 0 <= start_seconds < end <= duration):
            raise ValueError("Expected a finite interval within the video duration")
        interval = max(0.125, (end - start_seconds) / 96)
        stream.codec_context.thread_count = 2
        if interval >= 2:
            # Skip inter frames in the decoder. Seeking separately for each tile
            # would repeatedly decode the same GOP on long/high-frame-rate inputs.
            stream.codec_context.skip_frame = "NONKEY"
        container.seek(origin + int(start_seconds / stream.time_base), stream=stream)
        out.mkdir(parents=True)
        next_sample = start_seconds
        tiles = []
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            stamp = float((frame.pts-origin)*stream.time_base)
            if stamp >= end:
                break
            if stamp < next_sample:
                continue
            next_sample = start_seconds + (int((stamp-start_seconds)/interval)+1)*interval
            scale = min(240/frame.width, 135/frame.height)
            thumb = frame.reformat(width=max(1,round(frame.width*scale)),
                                   height=max(1,round(frame.height*scale)), format="bgr24").to_ndarray()
            detail = out / f"sample_{len(tiles)+1:03d}.jpg"
            width = min(frame.width, 800)
            detail_frame = frame.reformat(width=width, height=max(1,round(width*frame.height/frame.width)),
                                          format="bgr24").to_ndarray()
            if not cv2.imwrite(str(detail), detail_frame):
                raise OSError("Cannot write sampled frame")
            tiles.append((round(stamp,3), thumb, str(detail.relative_to(PROJECT_ROOT))))
    for offset in range(0, len(tiles), 24):
        sheet = np.zeros((4*161, 6*240, 3), dtype=np.uint8)
        panels = []
        for j, (stamp, thumb, detail) in enumerate(tiles[offset:offset+24]):
            y, x = (j//6)*161, (j%6)*240
            h, w = thumb.shape[:2]
            sheet[y:y+h,x:x+w] = thumb
            panel_id = offset+j+1
            cv2.putText(sheet, f"#{panel_id}  {stamp:.3f}s", (x+3,y+155),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (255,255,255), 1, cv2.LINE_AA)
            panels.append({"id":panel_id, "seconds":stamp, "image_path":detail})
        path = out / f"sheet_{offset//24+1}.jpg"
        if not cv2.imwrite(str(path), sheet):
            raise OSError("Cannot write contact sheet")
        images.append({"image_path":str(path)})
        sheets.append({"image_path":str(path.relative_to(PROJECT_ROOT)), "panels":panels})
    if not sheets:
        raise ValueError("No decodable samples in requested interval")
    selected = VLMClient().select_panels(images, question)
    by_id = {p["id"]: p for sheet in sheets for p in sheet["panels"]}
    candidates = {}
    for row in selected.get("panels", []):
        if isinstance(row, dict) and type(row.get("id")) is int and row["id"] in by_id:
            candidates[row["id"]] = {**by_id[row["id"]], "cue": str(row.get("cue", ""))}
            if len(candidates) == 8:
                break
    return {"status": "success" if candidates else "uncertain", "video_path": str(source.relative_to(PROJECT_ROOT)),
            "start_seconds": start_seconds, "end_seconds": end, "sampled_frames": len(tiles),
            **{k: selected[k] for k in ("usage", "model", "request_id", "model_latency_seconds") if k in selected},
            "sheets": [s["image_path"] for s in sheets], "candidates": list(candidates.values()),
            "evidence_scope": "Candidate panels only. Verify individual images before identifying subjects or counts."}
