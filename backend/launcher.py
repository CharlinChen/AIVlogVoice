"""Windows double-click launcher for the local API and built Vue app."""
import json
import os
import shutil
import socket
import subprocess
import threading
import urllib.request
import webbrowser

import uvicorn

from backend.config import PROJECT_ROOT, load_config


def build_frontend():
    root = PROJECT_ROOT / "frontend"
    index = root / "dist/index.html"
    sources = [*root.glob("*.json"), *root.glob("*.ts"), root / "index.html", *(root / "src").rglob("*")]
    if index.is_file() and any((root / "dist/assets").glob("*.js")) and not any(
        src.is_file() and src.stat().st_mtime_ns > index.stat().st_mtime_ns for src in sources
    ):
        return
    npm = shutil.which("npm.cmd")
    if not npm or not (root / "node_modules/.bin/vite.cmd").exists():
        raise RuntimeError("需要构建前端。请安装 Node.js 并在 frontend 目录执行 npm ci。")
    print("正在构建前端…", flush=True)
    subprocess.run([npm, "run", "build"], cwd=root, check=True)


def open_page(url):
    print(f"访问地址  {url}", flush=True)
    if os.environ.get("AIVLOG_NO_BROWSER") != "1":
        webbrowser.open(url)


def resume_pending(url, pending):
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for tid in pending:
        try:
            endpoint = url + "api/tasks/" + tid
            with local.open(endpoint, timeout=5) as r:
                if json.load(r)["status"] != "interrupted":
                    continue
            with local.open(endpoint + "/retry", data=b"", timeout=10):
                print(f"已恢复任务 {tid}", flush=True)
        except (OSError, ValueError) as exc:
            print(f"请在页面重试任务 {tid}：{exc}", flush=True)


def main():
    preview = PROJECT_ROOT / "data/processing-preview"
    use_preview = (not os.environ.get("AIVLOG_DATA_DIR") and not os.environ.get("AIVLOG_CONFIG")
                   and (preview / "workspaces").is_dir())
    if use_preview:
        os.environ["AIVLOG_DATA_DIR"] = str(preview)
    cfg = load_config()
    host, port = "127.0.0.1", int(cfg.server.get("port", 28736))
    if use_preview:
        port = 28737
    url = f"http://{host}:{port}/"
    print(f"任务目录  {cfg.workspaces_dir}", flush=True)
    with socket.socket() as probe:
        probe.settimeout(1)
        occupied = probe.connect_ex((host, port)) == 0
    if occupied:
        try:
            local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with local.open(url + "api/config", timeout=4) as response:
                config = json.load(response)
            if not isinstance(config, dict) or not {"model_profile", "profile", "moss"} <= config.keys():
                raise ValueError("unknown service")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"端口 {port} 被占用，无法确认服务身份。") from exc
        if not config.get("segment_reprocess_options"):
            raise RuntimeError("当前运行的是旧版后端。请先停止旧服务，再双击 start.bat 启用片段处理选项。")
        print("AIVlogVoice 已在运行。")
        open_page(url)
        return

    for key, name in (("bin", "ffmpeg"), ("ffprobe_bin", "ffprobe")):
        if not shutil.which(cfg.ffmpeg.get(key) or name):
            raise RuntimeError(f"找不到 {name}，请检查 PATH 或配置文件中的 ffmpeg 路径。")
    build_frontend()
    print("正在启动 AIVlogVoice，请保留此窗口。按 Ctrl+C 停止服务。", flush=True)
    from backend.services.workspace import read_json, TASK_ID_RE
    pending = [f.parent.name for f in sorted(cfg.workspaces_dir.glob("*/task.json"))
               if TASK_ID_RE.fullmatch(f.parent.name)
               and (read_json(f, {}) or {}).get("status") in ("running", "queued")]
    server = uvicorn.Server(uvicorn.Config("backend.main:app", host=host, port=port))

    def on_ready():
        while not server.started:
            if stopped.wait(0.2):
                return
        resume_pending(url, pending)
        open_page(url)

    stopped = threading.Event()
    threading.Thread(target=on_ready, daemon=True).start()
    try:
        server.run()
    finally:
        stopped.set()
    if not server.started:
        raise RuntimeError("服务未能启动，请检查上方日志。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"启动提示：{error}")
        raise SystemExit(1)
