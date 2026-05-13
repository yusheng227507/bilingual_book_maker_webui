"""
Bilingual Book Maker Web UI
使用 Streamlit 建立友善的雙語書籍翻譯網頁介面
支援非同步翻譯、任務追蹤、日誌保存、暫停/恢復功能
"""

import streamlit as st
import subprocess
import os
import time
import re
import json
import threading
import signal
from pathlib import Path
from datetime import datetime

st.set_page_config(
    page_title="Bilingual Book Maker",
    page_icon="📚",
    layout="wide"
)

LANGUAGES = {
    "Traditional Chinese": "繁體中文",
    "Simplified Chinese": "簡體中文",
    "Japanese": "日本語",
    "English": "English",
    "Korean": "한국어",
    "Spanish": "Español",
    "French": "Français",
    "German": "Deutsch",
}

OLLAMA_MODELS = ["llama3", "llama3.1", "llama3.2", "mistral", "qwen2.5", "phi3", "gemma2"]

SUPPORTED_EXTENSIONS = [".epub", ".txt", ".pdf", ".srt", ".md"]

OLLAMA_SERVERS = {
    "11434": "🔹 2080ti (port 11434) - 大模型",
    "11435": "🔸 A2000 (port 11435) - 小模型",
}

TASKS_DIR = Path("/app/translation_tasks")
TASKS_DIR.mkdir(exist_ok=True)

def check_ollama_status(port=11434):
    """檢查 Ollama 是否運行"""
    import socket
    try:
        socket.create_connection(("localhost", port), timeout=3)
        return True
    except (socket.timeout, ConnectionRefusedError, OSError):
        pass

    try:
        socket.create_connection(("host.docker.internal", port), timeout=3)
        return True
    except (socket.timeout, ConnectionRefusedError, OSError):
        pass

    return False

def get_ollama_api_base(port=11434):
    """取得 Ollama API 地址"""
    import socket
    try:
        socket.create_connection(("localhost", port), timeout=3)
        return f"http://localhost:{port}"
    except:
        return f"http://host.docker.internal:{port}"

def get_ollama_models(port=11434):
    """取得本地 Ollama 模型列表"""
    api_base = get_ollama_api_base(port)
    try:
        import urllib.request
        with urllib.request.urlopen(f"{api_base}/api/tags", timeout=10) as response:
            data = json.loads(response.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            return models
    except:
        return []

def get_model_size_gb(model_name, port=11434):
    """取得模型大小（GB）"""
    api_base = get_ollama_api_base(port)
    try:
        import urllib.request
        with urllib.request.urlopen(f"{api_base}/api/show/" + model_name, timeout=10) as response:
            data = json.loads(response.read().decode())
            size_bytes = data.get("size", 0)
            return size_bytes / (1024**3)
    except:
        return 0

def get_command_base(model_type, model_name, api_key, language, api_base=None, extra_args=None):
    """生成基礎命令"""
    cmd = ["python3", "/app/make_book.py"]

    if model_type == "ollama":
        cmd.extend(["--ollama_model", model_name])
    elif model_type == "openai":
        if api_key:
            cmd.extend(["--openai_key", api_key])
        if model_name and model_name != "gpt-3.5-turbo":
            cmd.extend(["--model", model_name])
        if api_base:
            cmd.extend(["--api_base", api_base])
    elif model_type == "google":
        cmd.extend(["--model", "google"])
    elif model_type == "gemini":
        if api_key:
            cmd.extend(["--gemini_key", api_key])
        cmd.extend(["--model", "gemini"])
    elif model_type == "claude":
        if api_key:
            cmd.extend(["--claude_key", api_key])
        cmd.extend(["--model", "claude"])

    if language:
        cmd.extend(["--language", language])

    if extra_args:
        cmd.extend(extra_args)

    return cmd

class TranslationTask:
    """翻譯任務類"""
    def __init__(self, task_id, file_path, model_type, model_name, language, ollama_port, test_mode):
        self.task_id = task_id
        self.file_path = file_path
        self.file_name = Path(file_path).name
        self.model_type = model_type
        self.model_name = model_name
        self.language = language
        self.ollama_port = ollama_port
        self.test_mode = test_mode
        self.status = "pending"  # pending, running, paused, completed, failed
        self.progress = 0
        self.output_lines = []
        self.start_time = None
        self.end_time = None
        self.process = None
        self.log_file = TASKS_DIR / f"{task_id}.log"
        self.info_file = TASKS_DIR / f"{task_id}.json"

    def save(self):
        """保存任務資訊到文件"""
        info = {
            "task_id": self.task_id,
            "file_path": self.file_path,
            "file_name": self.file_name,
            "model_type": self.model_type,
            "model_name": self.model_name,
            "language": self.language,
            "ollama_port": self.ollama_port,
            "test_mode": self.test_mode,
            "status": self.status,
            "progress": self.progress,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }
        with open(self.info_file, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

    def append_log(self, line):
        """追加日誌"""
        self.output_lines.append(line)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {line}\n")

    @staticmethod
    def load(task_id):
        """從文件加載任務"""
        info_file = TASKS_DIR / f"{task_id}.json"
        if not info_file.exists():
            return None
        with open(info_file, "r", encoding="utf-8") as f:
            info = json.load(f)
        task = TranslationTask(
            info["task_id"], info["file_path"], info["model_type"],
            info["model_name"], info["language"], info["ollama_port"], info["test_mode"]
        )
        task.status = info["status"]
        task.progress = info["progress"]
        if info.get("start_time"):
            task.start_time = datetime.fromisoformat(info["start_time"])
        if info.get("end_time"):
            task.end_time = datetime.fromisoformat(info["end_time"])
        log_file = TASKS_DIR / f"{task_id}.log"
        if log_file.exists():
            with open(log_file, "r", encoding="utf-8") as f:
                task.output_lines = [line.strip() for line in f.readlines()]
        return task

    @staticmethod
    def list_all():
        """列出所有任務"""
        tasks = []
        for f in TASKS_DIR.glob("*.json"):
            task_id = f.stem
            task = TranslationTask.load(task_id)
            if task:
                tasks.append(task)
        return sorted(tasks, key=lambda t: t.start_time or datetime.min, reverse=True)

def parse_progress(line):
    """解析進度資訊"""
    if "%" in line:
        match = re.search(r'(\d+)%', line)
        if match:
            return int(match.group(1))

    keywords = ["Translating", "Processing", "Saving", "Completed", "Error", "Failed"]
    for kw in keywords:
        if kw in line:
            return kw

    return None

def start_translation(task_id, file_path, model_type, model_name, api_key, language, api_base, test_mode, ollama_port):
    """在後台線程中執行翻譯"""
    task = TranslationTask.load(task_id)
    if not task:
        return

    task.status = "running"
    task.start_time = datetime.now()
    task.save()

    cmd = get_command_base(model_type, model_name, api_key, language, api_base)
    cmd.extend(["--book_name", str(file_path)])
    if test_mode:
        cmd.append("--test")

    env = os.environ.copy()
    if api_key and model_type == "openai":
        env["OPENAI_API_KEY"] = api_key

    if model_type == "ollama":
        cmd.extend(["--api_base", f"http://localhost:{ollama_port}/v1"])

    task.append_log(f"開始翻譯: {' '.join(cmd)}")

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1
    )
    task.process = process
    task.save()

    for line in iter(process.stdout.readline, ''):
        if line:
            line = line.strip()
            task.append_log(line)

            progress_info = parse_progress(line)
            if isinstance(progress_info, int):
                task.progress = progress_info
            elif progress_info == "Completed":
                task.status = "completed"
            elif progress_info == "Error" or progress_info == "Failed":
                task.status = "failed"

            task.save()

    process.wait()
    task.end_time = datetime.now()

    if task.status == "running":
        task.status = "completed" if process.returncode == 0 else "failed"

    task.save()

def pause_translation(task_id):
    """暫停翻譯"""
    task = TranslationTask.load(task_id)
    if task and task.process:
        try:
            os.kill(task.process.pid, signal.SIGSTOP)
            task.status = "paused"
            task.save()
            return True
        except:
            return False
    return False

def resume_translation(task_id):
    """恢復翻譯"""
    task = TranslationTask.load(task_id)
    if task and task.process:
        try:
            os.kill(task.process.pid, signal.SIGCONT)
            task.status = "running"
            task.save()
            return True
        except:
            return False
    return False

def stop_translation(task_id):
    """停止翻譯"""
    task = TranslationTask.load(task_id)
    if task and task.process:
        try:
            task.process.terminate()
            task.status = "failed"
            task.end_time = datetime.now()
            task.append_log("翻譯已手動停止")
            task.save()
            return True
        except:
            return False
    return False

def get_output_path(input_path, suffix="_bilingual"):
    """取得輸出檔案路徑"""
    path = Path(input_path)
    return path.parent / f"{path.stem}{suffix}{path.suffix}"

def render_task_card(task):
    """渲染任務卡片"""
    status_icon = {
        "pending": "⏳",
        "running": "🔄",
        "paused": "⏸️",
        "completed": "✅",
        "failed": "❌"
    }

    duration = ""
    if task.start_time:
        end = task.end_time or datetime.now()
        duration = f"耗時: {(end - task.start_time).seconds // 60}分"

    with st.container():
        col1, col2, col3 = st.columns([3, 1, 1])
        with col1:
            st.markdown(f"**{status_icon.get(task.status, '❓')} {task.file_name}**")
            st.caption(f"{task.model_name} → {task.language} | {task.status} | {task.progress}%")
        with col2:
            if task.status == "running":
                st.progress(task.progress / 100)
            elif task.status == "completed":
                st.success("完成")
            elif task.status == "failed":
                st.error("失敗")
            elif task.status == "paused":
                st.warning("暫停")
        with col3:
            if task.status in ["running", "paused"]:
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("⏹️", key=f"stop_{task.task_id}", help="停止"):
                        stop_translation(task.task_id)
                        st.rerun()
                with col_b:
                    if task.status == "running" and st.button("⏸️", key=f"pause_{task.task_id}", help="暫停"):
                        pause_translation(task.task_id)
                        st.rerun()
                    elif task.status == "paused" and st.button("▶️", key=f"resume_{task.task_id}", help="恢復"):
                        resume_translation(task.task_id)
                        st.rerun()

        if task.status == "completed":
            output_path = get_output_path(task.file_path)
            if output_path.exists():
                with open(output_path, "rb") as f:
                    st.download_button(
                        label=f"📥 下載 {output_path.name}",
                        data=f,
                        file_name=output_path.name,
                        mime="application/octet-stream",
                        key=f"download_{task.task_id}"
                    )
            else:
                st.warning("輸出檔案不存在")

        if task.status == "failed" and task.output_lines:
            with st.expander("📝 錯誤日誌"):
                st.code("\n".join(task.output_lines[-20:]), language=None)

        st.divider()

def main():
    st.title("📚 Bilingual Book Maker")
    st.markdown("使用 AI 翻譯電子書，支援雙語輸出 | 非同步執行，可暫停/恢復")

    if "current_ollama_port" not in st.session_state:
        st.session_state.current_ollama_port = "11434"

    tab1, tab2 = st.tabs(["🚀 翻譯", "📋 任務歷史"])

    with tab1:
        with st.sidebar:
            st.header("⚙️ 設定")

            model_type = st.selectbox(
                "翻譯模型",
                ["ollama", "openai", "google", "gemini", "claude"],
                index=0,
                format_func=lambda x: {
                    "ollama": "🤖 Ollama (本地免費)",
                    "openai": "💬 OpenAI (GPT)",
                    "google": "🌐 Google 翻譯 (免費)",
                    "gemini": "✨ Google Gemini",
                    "claude": "🧠 Claude"
                }[x]
            )

            api_key = None
            api_base = None
            model_name = None

            if model_type == "ollama":
                st.header("🔌 Ollama 伺服器")
                ollama_port = st.selectbox(
                    "選擇伺服器",
                    options=[k for k, v in OLLAMA_SERVERS.items()],
                    format_func=lambda x: OLLAMA_SERVERS[x],
                    index=0,
                    key="ollama_port_select"
                )

                if not check_ollama_status(int(ollama_port)):
                    st.error(f"⚠️ Ollama port {ollama_port} 未運行")
                else:
                    st.success(f"✅ Ollama port {ollama_port} 已連接")

                available_models = get_ollama_models(int(ollama_port))
                if available_models:
                    st.success(f"找到 {len(available_models)} 個模型")
                    if "ollama_model" not in st.session_state:
                        st.session_state.ollama_model = available_models[0]
                    model_name = st.selectbox(
                        "選擇模型",
                        available_models,
                        index=available_models.index(st.session_state.ollama_model) if st.session_state.ollama_model in available_models else 0,
                        key="model_selector"
                    )
                    st.session_state.ollama_model = model_name
                    model_size = get_model_size_gb(model_name, int(ollama_port))
                    if model_size > 0:
                        st.info(f"模型大小: {model_size:.1f}GB")
                else:
                    st.warning("未找到本地模型")
                    model_name = st.selectbox("選擇模型", OLLAMA_MODELS)

            elif model_type == "openai":
                api_key = st.text_input("OpenAI API Key", type="password")
                model_name = st.selectbox("選擇模型", ["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "gpt-5-mini"])
                use_proxy = st.checkbox("使用代理")
                if use_proxy:
                    api_base = st.text_input("API Base URL", placeholder="http://127.0.0.1:7890/v1")

            elif model_type == "google":
                st.info("Google 翻譯免費但有速率限制")

            elif model_type == "gemini":
                api_key = st.text_input("Gemini API Key", type="password")
                model_name = st.selectbox("選擇模型", ["gemini", "geminipro"])

            elif model_type == "claude":
                api_key = st.text_input("Claude API Key", type="password")
                model_name = st.selectbox("選擇模型", ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229"])

            st.header("🌍 語言設定")
            target_language = st.selectbox("目標語言", list(LANGUAGES.keys()), key="lang_select_main")

            with st.expander("⚡ 進階選項"):
                test_mode = st.checkbox("測試模式（只翻譯前10段）", value=False)
                parallel_workers = st.slider("平行處理線程數", 1, 8, 1)
                use_context = st.checkbox("使用上下文翻譯", value=False)
                extra_args = []
                if parallel_workers > 1:
                    extra_args.extend(["--parallel-workers", str(parallel_workers)])
                if use_context:
                    extra_args.append("--use_context")

        col1, col2 = st.columns([1, 1])

        with col1:
            st.header("📤 上傳檔案")
            uploaded_file = st.file_uploader(
                "選擇電子書檔案",
                type=["epub", ".txt", "pdf", "srt", "md"],
                help="支援 epub, txt, pdf, srt, md 格式"
            )

            if uploaded_file:
                st.info(f"已選擇: {uploaded_file.name}")
                books_dir = Path("/app/books")
                books_dir.mkdir(exist_ok=True)
                target_path = books_dir / uploaded_file.name
                with open(target_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                st.session_state.uploaded_file_path = str(target_path)
                st.session_state.uploaded_file_name = uploaded_file.name

        with col2:
            st.header("📖 翻譯設定")
            if "uploaded_file_name" in st.session_state:
                st.info(f"📖 檔案：{st.session_state.uploaded_file_name}")
            target_language = st.selectbox("目標語言", list(LANGUAGES.keys()), key="lang_select_2")
            st.info(f"翻譯設定：{model_type} + {model_name} → {target_language}")

        if "uploaded_file_path" in st.session_state:
            if st.button("🚀 開始翻譯", type="primary", use_container_width=True):
                if model_type == "ollama" and not check_ollama_status(int(ollama_port)):
                    st.error("Ollama 未運行")
                else:
                    task_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                    task = TranslationTask(
                        task_id,
                        st.session_state.uploaded_file_path,
                        model_type,
                        model_name,
                        target_language,
                        int(ollama_port),
                        test_mode
                    )
                    task.save()

                    thread = threading.Thread(
                        target=start_translation,
                        args=(task_id, st.session_state.uploaded_file_path, model_type, model_name, api_key, target_language, api_base, test_mode, int(ollama_port))
                    )
                    thread.start()

                    st.success(f"翻譯已開始！任務 ID: {task_id}")
                    time.sleep(1)
                    st.rerun()

        running_tasks = [t for t in TranslationTask.list_all() if t.status == "running"]
        if running_tasks:
            st.markdown("### 🔄 進行中的翻譯")
            for task in running_tasks:
                render_task_card(task)

    with tab2:
        st.header("📋 翻譯歷史")
        all_tasks = TranslationTask.list_all()

        if not all_tasks:
            st.info("還沒有翻譯任務")
        else:
            for task in all_tasks:
                render_task_card(task)

    st.markdown("---")
    st.markdown("""
    ### 💡 使用說明
    1. 選擇翻譯模型（推薦 Ollama 免費）
    2. 選擇目標語言
    3. 上傳電子書
    4. 點擊開始翻譯
    5. 翻譯會在後台執行，頁面不會卡住
    6. 可以暫停、恢復、停止翻譯
    7. 所有翻譯歷史都會保存在「任務歷史」頁籤
    """)

if __name__ == "__main__":
    main()