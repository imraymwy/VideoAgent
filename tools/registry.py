
from tools.video_tools import (
    get_video_info,
    extract_frames
)


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_video_info",
            "description": (
                "获取视频的帧率、分辨率、"
                "总帧数和视频时长。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": (
                            "视频文件名或路径，"
                            "例如test.mp4"
                        )
                    }
                },
                "required": ["video_path"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "extract_frames",
            "description": (
                "按照指定时间间隔从视频中"
                "提取图片帧并保存到本地，"
                "返回图片路径及时间戳。"
                "该工具不具备物体识别能力。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_path": {
                        "type": "string",
                        "description": "视频文件名或路径"
                    },
                    "interval_seconds": {
                        "type": "number",
                        "description": "抽帧时间间隔，单位秒",
                        "default": 1.0,
                        "exclusiveMinimum": 0
                    },
                    "max_frames": {
                        "type": "integer",
                        "description": "最大抽帧数量",
                        "default": 20,
                        "minimum": 1,
                        "maximum": 100
                    }
                },
                "required": ["video_path"],
                "additionalProperties": False
            }
        }
    }
]


TOOL_FUNCTIONS = {
    "get_video_info": get_video_info,
    "extract_frames": extract_frames
}
