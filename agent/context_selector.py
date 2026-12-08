
import re


VIDEO_PATTERN = re.compile(
    r'[\w./-]+\.(?:mp4|avi|mov|mkv|webm)',
    re.IGNORECASE
)


def extract_video_paths(text):

    return set(
        VIDEO_PATTERN.findall(text)
    )
