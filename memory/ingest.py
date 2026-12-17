"""Translate direct MCP results without promoting retrieval, model times or missing observations."""
from tools.path_utils import resolve_video_path


def ingest(store, task, call, payload, source_frames):
    name, args = call["name"],call["args"]
    video = task["video_id"]
    path = payload.get("video_path") or args.get("video_path")
    if path and resolve_video_path(path)!=resolve_video_path(task["active_video"]):
        return []
    if name=="get_video_info" and path:
        store.global_memory(video,payload)
    if name=="build_segment_index" and path and payload.get("status")=="success":
        store.segments(video,payload["index_id"])
    frames = payload.get("frames",[]) if name=="extract_frames" else [payload]
    if path and name in ("extract_frame_at_timestamp","extract_frames"):
        source_frames.update({r["image_path"]:r["timestamp_seconds"] for r in frames
                              if "image_path" in r and "timestamp_seconds" in r})
    rows = []
    bounds = [None,None]
    media = []
    status = "error" if payload.get("error") else "observed"
    if name=="video_question_answer" and path:
        bounds = [payload.get("source_start_seconds"),payload.get("source_last_frame_seconds")]
        media = [payload["clip_path"]] if payload.get("clip_path") else []
        if payload.get("status")!="success" and status!="error":
            status="uncertain"
        rows.append((bounds,status,payload.get("evidence",{}),media))
    elif name=="visual_question_answer":
        for row in payload.get("observations",[]):
            image = row["image_path"]
            if image in source_frames:
                t = source_frames[image]
                rows.append(([t,t],"observed" if row["status"]=="answered" else "uncertain",row,[image]))
    elif name=="detect_objects" and payload.get("image_path") in source_frames:
        t = source_frames[payload["image_path"]]
        rows.append(([t,t],status,{"class_counts":payload.get("class_counts")},[payload[k] for k in
                     ("image_path","annotated_image","detection_result_file") if payload.get(k)]))
    elif name=="track_objects" and path:
        rows.append((bounds,status,{"track_count":payload.get("unique_track_count")},
                     [payload["full_trajectory_file"]] if payload.get("full_trajectory_file") else []))
    elif name=="search_segments":
        for row in payload.get("results",[]):
            if row.get("video_id")==video:
                rows.append(([row["start_seconds"],row["end_seconds"]],"candidate",row,row.get("source_artifact_refs",[])))
    return [store.put(video,task["task_id"],name,args.get("question") or args.get("query") or task["objective"],
                      times,payload.get("model"),args,verification,observation,refs,
                      {"tool_call_id":call["id"],"result":payload}) for times,verification,observation,refs in rows]
