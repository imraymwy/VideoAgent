
from tools.video_tools import get_video_info


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_video_info",
            "description": (
                "获取视频的基本信息，包括帧率、"
                "分辨率、总帧数和视频时长。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "视频文件路径"
                    }
                },
                "required": ["video_path"],
                "additionalProperties": False
            }
        }
    }
]


TOOL_FUNCTIONS = {
    "get_video_info": get_video_info
}
