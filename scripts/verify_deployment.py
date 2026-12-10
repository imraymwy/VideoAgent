"""Run from an isolated deployment copy after starting compose -p videoagent-v2-test."""
import argparse
import json
import re
import subprocess
import time
from urllib.request import Request, urlopen

PROJECT = "videoagent-v2-test"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compose(*args):
    return command("docker", "compose", "-p", PROJECT, *args)


# All process lookup and signalling take place inside the selected backend.
PROCESS_CHECK = """
import psutil, sys
matches = []
for proc in psutil.process_iter(['cmdline']):
    if (proc.info['cmdline'] or [])[1:] == ['-m', 'mcp_servers.vision_server']:
        parent = proc.parent()
        if parent and 'uvicorn' in parent.cmdline() and 'api.main:app' in parent.cmdline():
            matches.append((parent, proc))
if len(matches) != 1:
    sys.exit('Expected one uvicorn-owned vision child')
parent, child = matches[0]
print(parent.pid, child.pid)
if sys.argv[-1] == 'terminate':
    child.terminate()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", action="store_true", help="terminate the isolated MCP child")
    args = parser.parse_args()
    cid = compose("ps", "-q", "backend")
    assert cid and command("docker", "inspect", "-f",
                           '{{index .Config.Labels "com.docker.compose.project"}}', cid) == PROJECT
    port = compose("port", "frontend", "80")
    assert port.startswith("127.0.0.1:")
    base = "http://" + port

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        return urlopen(Request(base + path, data=data, headers={"Content-Type": "application/json"}), timeout=610)

    def api(path, body=None):
        with request(path, body) as response:
            return json.load(response)

    def stream(prompt):
        start = time.monotonic()
        print("POST /api/chat/stream", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        events = []
        name = None
        with request("/api/chat/stream", dict(session_id=sid, message=prompt)) as response:
            assert response.headers.get_content_type() == "text/event-stream"
            for raw in response:
                line = raw.decode().rstrip("\r\n")
                if line.startswith(":"):
                    print(round(time.monotonic()-start, 3), line)
                elif line.startswith("event: "):
                    name = line[7:]
                elif line.startswith("data: "):
                    payload = json.loads(line[6:])
                    elapsed = time.monotonic()-start
                    events.append((name, elapsed, payload))
                    print(round(elapsed, 3), name, payload if name == "tool_result" else "")
        names = [name for name, _, _ in events]
        assert names[0] == "accepted" and names[-2:] == ["answer", "done"] and "error" not in names
        assert {"controller", "start", "tool_requested", "tool_result"} <= set(names)
        assert events[-1][1] - events[0][1] > 0.25, "Inconclusive progressive delivery"
        return [data for name, _, data in events if name == "tool_result"]

    with request("/") as response:
        html = response.read().decode()
    assets = re.findall(r'(?:href|src)="(/assets/[^"]+)"', html)
    assert assets
    for asset in assets:
        with request(asset) as response:
            assert response.status == 200 and response.headers.get_content_type() != "text/html"
    assert api("/health/live")["status"] == "ok"
    assert api("/health/ready")["status"] == "ready"
    assert api("/health")["registered_tools"] == 10
    assert isinstance(api("/api/sessions"), list)
    sid = api("/api/sessions", {})["session_id"]
    print("test session", sid)
    prompt = ("请仅调用 read_detection_details 读取 outputs/detections/frame_000030_a4f26262.json "
              "的第一条检测，回答置信度。不要重新检测。")
    answer = api("/api/chat", dict(session_id=sid, message=prompt))
    assert "0.8192" in answer["answer"] or "81.92" in answer["answer"]
    path = f"/api/sessions/{sid}/messages"
    history = api(path)
    assert history["messages"]
    compose("restart", "backend")
    for attempt in range(90):
        try:
            if api("/health/ready")["status"] == "ready":
                break
        except OSError:
            pass
        time.sleep(1)
    assert api(path) == history
    generation = api("/health")["mcp"]["generation"]
    inspect = ("docker", "inspect", "-f", "{{.RestartCount}}", cid)
    count = command(*inspect)
    proc = ("exec", "-T", "backend", "python", "-c", PROCESS_CHECK)
    before = compose(*proc, "terminate" if args.fault else "inspect").split()
    results = stream(prompt + "请再次读取同一个文件。")
    assert all(item["tool_name"] != "detect_objects" for item in results)
    reads = [item for item in results if item["tool_name"] == "read_detection_details"]
    assert reads and reads[-1]["status"] == "success"
    after = compose(*proc, "inspect").split()
    final_generation = api("/health")["mcp"]["generation"]
    print("API/MCP PID", before, after, "generation", generation, final_generation,
          "restart count", count, command(*inspect))
    if args.fault:
        assert before[0] == after[0] and before[1] != after[1] and command(*inspect) == count
        assert final_generation > generation and any(item["mcp_recovery"]["reconnected"] for item in reads)
    assert compose("ps", "-q", "backend") == cid


if __name__ == "__main__":
    main()
