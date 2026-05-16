import asyncio
import os
import re
import sys
import time
import argparse
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from bilibili_api import video, ass, Credential
from bilibili_api.exceptions import ArgsException
# from bilibili_api.utils import network
from openai import AsyncOpenAI
import logging
import httpx

# 配置 logging — 必须在任何 logging 调用之前执行
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ---- 将 nvidia CUDA DLL 目录加入 Windows DLL 搜索路径 ----
# nvidia-cublas-cu12 / nvidia-cudnn-cu12 会把 DLL 安装到 site-packages/nvidia/*/bin
# ctranslate2 通过系统 DLL 搜索路径加载这些库，需要提前把路径加进去
_cuda_dll_roots = [
    os.path.join(os.path.dirname(__file__), ".venv", "Lib", "site-packages", "nvidia", "cublas", "bin"),
    os.path.join(os.path.dirname(__file__), ".venv", "Lib", "site-packages", "nvidia", "cudnn", "bin"),
    os.path.join(os.path.dirname(__file__), ".venv", "Lib", "site-packages", "nvidia", "cuda_nvrtc", "bin"),
]
if sys.platform == "win32":
    for _dll_dir in _cuda_dll_roots:
        if os.path.isdir(_dll_dir):
            os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")
            logging.debug(f"📂 已添加 DLL 搜索路径: {_dll_dir}")
        else:
            logging.warning(f"⚠️ CUDA DLL 目录不存在: {_dll_dir}")

    # 在导入 ctranslate2 之前，手动预加载关键 CUDA DLL
    # ctransplate2 的 C++ 层使用 LoadLibrary，对 os.add_dll_directory 不敏感
    import ctypes
    _cuda_dll_names = ["cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll"]
    for _dll_name in _cuda_dll_names:
        for _dll_dir in _cuda_dll_roots:
            _dll_path = os.path.join(_dll_dir, _dll_name)
            if os.path.isfile(_dll_path):
                try:
                    ctypes.CDLL(_dll_path)
                    logging.debug(f"🔧 预加载 DLL: {_dll_path}")
                except Exception as _e:
                    logging.debug(f"⚠️ 预加载 DLL 失败 {_dll_path}: {_e}")
                break

# ============================================================
# 配置
# ============================================================
BVID = os.getenv("BILI_BVID", "BV1xx411c7XU")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key")
DEEPSEEK_REASONING = os.getenv("DEEPSEEK_REASONING", "true").lower() == "true"
CREDENTIAL = Credential(
    sessdata=os.getenv("BILI_SESSDATA", ""),
    bili_jct=os.getenv("BILI_BILI_JCT", ""),
    buvid3=os.getenv("BILI_BUVID3", ""),
)

# ---- 强制 Whisper 模式 ----
FORCE_WHISPER = os.getenv("FORCE_WHISPER", "false").lower() == "true"

# ---- ASR 配置 ----
# 模式: "local" = 本地 faster-whisper, "api" = 调用远程 Whisper API
ASR_MODE = os.getenv("ASR_MODE", "local")
# API 模式下的配置（兼容 OpenAI 格式的供应商，如硅基流动、OpenAI、Groq 等）
ASR_API_KEY = os.getenv("ASR_API_KEY", "")
ASR_BASE_URL = os.getenv("ASR_BASE_URL", "https://api.siliconflow.cn/v1")
# API 模式用的模型名（硅基流动常用 FunAudioLLM/SenseVoiceSmall，OpenAI 用 whisper-1）
ASR_API_MODEL = os.getenv("ASR_API_MODEL", "FunAudioLLM/SenseVoiceSmall")
# 本地模式用的模型名/路径：tiny/base/small/medium/large-v3，或 .pt 文件路径
ASR_MODEL = os.getenv("ASR_MODEL", "base")
ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "zh")
# 本地推理设备: "auto"(自动检测) / "cuda" / "cpu"
ASR_DEVICE = os.getenv("ASR_DEVICE", "auto")

# 下载目录
DOWNLOAD_DIR = Path(os.getenv("DOWNLOAD_DIR", "downloads"))

# ============================================================
# 验证凭证是否有效，并尝试自动刷新。
# 返回 True 表示凭证可用，False 表示不可用。
# ============================================================
async def test_credential():
    try:
        # 1. 必须先有 SESSDATA
        if not CREDENTIAL.has_sessdata():
            logging.warning("凭证缺少 SESSDATA，请从浏览器获取并填入。")
            return False

        # 2. 如果 access_token 过期，尝试刷新
        if not await CREDENTIAL.check_valid():
            logging.info("access_token 已过期，尝试用 SESSDATA 刷新...")
            try:
                await CREDENTIAL.refresh()
                logging.info("凭证刷新成功")
            except Exception as e:
                logging.warning(f"凭证刷新失败，SESSDATA 可能已过期: {e}")
                return False

        # 3. 最终确认
        if await CREDENTIAL.check_valid():
            logging.info(f"凭证有效，当前用户UID: {CREDENTIAL.dedeuserid}")
            return True
        else:
            logging.warning("凭证验证未通过")
            return False

    except Exception as e:
        logging.warning(f"凭证检测过程异常: {e}")
        return False

# ============================================================
# 1. 获取外挂字幕（CC字幕）并转为纯文本
# ============================================================
async def get_subtitles(bvid: str) -> str:
    v = video.Video(bvid=bvid, credential=CREDENTIAL)
    info = await v.get_info()
    cid = info["cid"]
    aid = info["aid"]
    logging.debug(f"视频 aid: {aid}, cid: {cid}")

    # 1. 获取 AssSubtitleObject 实例（之前这里是出错的根源）
    subtitle_obj = await ass.request_subtitle_languages(
        obj=v,
        cid=cid,
        credential=CREDENTIAL
    )

    try:
        lan_codes, lan_docs = subtitle_obj.get_lan_list()
        logging.debug(f"可用语言代码: {lan_codes}，语言描述: {lan_docs}")

        # preferred = ["zh-CN", "ai-zh", "zh-Hans", "zh", "en"]
        preferred = [ "en", "en-ai", "zh-CN", "ai-zh", "zh-Hans", "zh"]
        chosen = next((code for code in preferred if code in lan_codes), None)
        if not chosen and lan_codes:
            chosen = lan_codes[0]

        if not chosen:
            logging.warning("没有找到任何字幕语言")
            return ""

        # 获取 AssSubtitleObject 内部的字幕信息列表（私有属性，但可用）
        # 从源码看，self.__json_lan_list 存储了语言列表，每个包含 subtitle_url
        # 我们可以通过 get_lan_list 返回的代码去匹配 url
        # 更简洁：直接调用 request_ass_data_json 仍然可能 403，所以手动找 url
        subtitle_url = None
        for sub_info in subtitle_obj._AssSubtitleObject__json_lan_list:  # 私有属性访问方式
            if sub_info.get("lan") == chosen or sub_info.get("lan_doc") == chosen:
                subtitle_url = sub_info["subtitle_url"]
                if not subtitle_url.startswith("https:"):
                    subtitle_url = "https:" + subtitle_url
                break

        if not subtitle_url:
            logging.warning(f"未能找到 {chosen} 的字幕 URL")
            return ""

        # 手动下载，带完整的浏览器头
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Referer": "https://www.bilibili.com/",
            "Origin": "https://www.bilibili.com",
        }
        # 如果 Credential 有 cookie，可以添加到 headers（但一般字幕 CDN 不需要 Cookie）
        # 为了保险，可以带上
        if CREDENTIAL.sessdata:
            headers["Cookie"] = f"SESSDATA={CREDENTIAL.sessdata}; buvid3={CREDENTIAL.buvid3}; bili_jct={CREDENTIAL.bili_jct}"

        async with httpx.AsyncClient() as client:
            resp = await client.get(subtitle_url, headers=headers)
            resp.raise_for_status()
            subtitle_json = resp.json()

        lines = [item["content"] for item in subtitle_json["body"]]
        full_text = " ".join(lines).strip()
        return re.sub(r"\s+", " ", full_text)

    except Exception as e:
        logging.warning(f"字幕获取失败: {e}")
        return ""

# ============================================================
# 2. 下载 B站视频音频流
# ============================================================
async def download_audio(bvid: str, output_dir: Path = DOWNLOAD_DIR) -> Path | None:
    """下载 B站视频的最佳可用音频流，保存为 .m4a 文件。

    Args:
        bvid: 视频 BVID
        output_dir: 输出目录

    Returns:
        下载的音频文件路径，失败返回 None
    """
    from bilibili_api import video as video_mod

    v = video.Video(bvid=bvid, credential=CREDENTIAL)
    info = await v.get_info()
    cid = info["cid"]
    title = info["title"]

    # 清理标题作为文件名
    safe_title = re.sub(r'[\\/:*?"<>|]', "_", title).strip()
    if not safe_title:
        safe_title = bvid

    logging.info(f"📥 获取视频音频流: {title} (cid={cid})")

    # 获取下载 URL
    download_data = await v.get_download_url(cid=cid)
    detecter = video_mod.VideoDownloadURLDataDetecter(download_data)

    # 检测是否为 DASH（音视频分离）流
    if not detecter.check_video_and_audio_stream():
        logging.warning("该视频没有分离的音频流，无法单独下载音频")
        return None

    # 解析所有流，选择质量最高的音频（Dolby 对 ASR 无帮助，只用标准音频流）
    audio_quality_priority = [
        video_mod.AudioQuality.HI_RES,     # Hi-Res 无损 (30251)
        video_mod.AudioQuality._192K,      # 192K (30280)
        video_mod.AudioQuality._132K,      # 132K (30232)
        video_mod.AudioQuality._64K,       # 64K (30216)
    ]
    audio_streams = detecter.detect(
        # 只提取音频流，忽略视频流
        video_max_quality=video_mod.VideoQuality._360P,
        video_min_quality=video_mod.VideoQuality._360P,
        audio_max_quality=video_mod.AudioQuality.HI_RES,
    )
    # 筛选出 AudioStreamDownloadURL
    audio_streams = [s for s in audio_streams if isinstance(s, video_mod.AudioStreamDownloadURL)]

    if not audio_streams:
        logging.warning("未找到任何音频流")
        return None

    # 按优先级选择最佳音频
    chosen_stream = None
    for q in audio_quality_priority:
        matches = [s for s in audio_streams if s.audio_quality == q]
        if matches:
            chosen_stream = matches[0]
            break
    if not chosen_stream:
        chosen_stream = audio_streams[-1]  # 降级到最后一个

    logging.info(f"🎵 选择音频流: {chosen_stream.audio_quality.name}")

    # 确保输出目录存在
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{safe_title}.m4a"

    # 下载音频
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.bilibili.com/",
    }

    logging.info(f"⏬ 开始下载音频 -> {output_path.name}")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0)) as client:
            async with client.stream("GET", chosen_stream.url, headers=headers) as resp:
                resp.raise_for_status()
                total_size = int(resp.headers.get("content-length", 0))
                downloaded = 0
                last_log_time = time.time()

                with open(output_path, "wb") as f:
                    async for chunk in resp.aiter_bytes(65536):
                        f.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if total_size > 0 and now - last_log_time >= 5:
                            pct = downloaded / total_size * 100
                            logging.info(f"  下载进度: {downloaded / 1024 / 1024:.1f}MB / {total_size / 1024 / 1024:.1f}MB ({pct:.1f}%)")
                            last_log_time = now

        file_size_mb = output_path.stat().st_size / 1024 / 1024
        logging.info(f"✅ 音频下载完成: {output_path} ({file_size_mb:.1f}MB)")
        return output_path

    except Exception as e:
        logging.error(f"❌ 音频下载失败: {e}")
        if output_path.exists():
            output_path.unlink()
        return None

# ============================================================
# 3. 语音转文字（ASR）
#    支持两种模式:
#      - "local": 本地 faster-whisper（默认，无需 API Key，完全离线）
#      - "api":   调用远程 Whisper API（兼容 OpenAI 格式）
# ============================================================

async def transcribe_audio_api(audio_path: Path) -> str:
    """通过远程 Whisper API 进行语音转文字。"""
    if not ASR_API_KEY:
        return "⚠️ ASR_API_KEY 未配置，无法使用 API 模式。"

    client = AsyncOpenAI(
        api_key=ASR_API_KEY,
        base_url=ASR_BASE_URL,
    )

    try:
        logging.info(f"🎤 正在调用远程 Whisper API (model={ASR_API_MODEL})...")
        with open(audio_path, "rb") as audio_file:
            kwargs = dict(
                model=ASR_API_MODEL,
                file=audio_file,
                response_format="text",
            )
            if ASR_LANGUAGE:
                kwargs["language"] = ASR_LANGUAGE
            response = await client.audio.transcriptions.create(**kwargs)
        text = response.strip() if isinstance(response, str) else response.text.strip()
        logging.info(f"✅ ASR 完成，转写文本长度: {len(text)} 字符")
        return text

    except Exception as e:
        error_msg = f"❌ API ASR 调用失败: {e}"
        logging.error(error_msg)
        return error_msg


def _resolve_device_for_whisper() -> str:
    """ASR_DEVICE → device 的前半段公共判断（cpu/cuda 强制时直接返回，auto 留空）。

    Returns:
        当 ASR_DEVICE 为 cpu/cuda 时返回对应值；为 auto 时返回空字符串 ""，
        由调用方自行检测 GPU。
    """
    if ASR_DEVICE == "cpu":
        logging.info("   ASR_DEVICE=cpu → 强制 CPU 推理")
        return "cpu"
    if ASR_DEVICE == "cuda":
        logging.info("   ASR_DEVICE=cuda → 强制 GPU (CUDA) 推理")
        return "cuda"
    # ASR_DEVICE == "auto" → 返回 ""，由各后端自行检测 GPU
    return ""


async def transcribe_audio_local(audio_path: Path) -> str:
    """通过本地模型进行语音转文字。
    
    支持后端类型:
      - 使用 faster-whisper（自动下载或使用缓存）
    """
    model_spec = ASR_MODEL  # 可以是模型名 (base/small/...)

    # ---- 使用 faster-whisper ----
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return "⚠️ faster-whisper 未安装。请执行: uv add faster-whisper 或 pip install faster-whisper"

    model_size = model_spec  # tiny/base/small/medium/large-v3
    logging.info(f"🎤 正在加载本地 Whisper 模型 ({model_size})，首次运行会自动下载...")

    # 设置 Hugging Face 国内镜像站（避免代理 SSL 问题 + 下载更快）
    import os as _os
    _os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    logging.info(f"🔗 Hugging Face 镜像: {_os.environ['HF_ENDPOINT']}")

    # 让 huggingface_hub 使用无代理的 httpx 客户端（绕过 dev-sidecar 系统代理）
    try:
        from huggingface_hub import configure_http_backend
        import httpx as _httpx
        def _no_proxy_backend() -> _httpx.Client:
            return _httpx.Client(proxy=None, verify=True, timeout=_httpx.Timeout(60.0, connect=30.0))
        configure_http_backend(_no_proxy_backend)
        logging.info("🔓 已配置 huggingface_hub 直连（绕过系统代理）")
    except ImportError:
        logging.debug("huggingface_hub.configure_http_backend 不可用（旧版本 huggingface_hub），跳过")


    # ---- 自动检测 GPU/CPU ----
    device = _resolve_device_for_whisper()
    if device == "cpu":
        compute_type = "int8"
    else:
        # device 要么是 "cuda"（强制），要么是 ""（auto 需自行检测）
        if not device:
            # 用 faster-whisper 自己的方式检测 CUDA
            try:
                from faster_whisper.utils import get_supported_compute_types
                supported = get_supported_compute_types(device_name="cuda", model_size_or_path=model_size)
                device = "cuda"
                compute_type = "float16" if "float16" in supported else supported[0]
                logging.info(f"🚀 检测到 GPU (CUDA)，使用 compute_type={compute_type}")
            except Exception:
                try:
                    import ctranslate2
                    gpu_count = ctranslate2.get_cuda_device_count()
                    if gpu_count > 0:
                        device = "cuda"
                        compute_type = "int8_float16"
                        logging.info(f"🚀 检测到 GPU (CUDA x{gpu_count})，使用 compute_type={compute_type}")
                    else:
                        raise RuntimeError("CUDA device count is 0")
                except Exception:
                    device = "cpu"
                    compute_type = "int8"
                    logging.info(f"🖥️ 未检测到 GPU，使用 CPU (compute_type=int8)")
        else:
            # device == "cuda"（强制 GPU），用 int8_float16 作为默认 compute_type
            compute_type = "int8_float16"
            logging.info(f"   ASR_DEVICE=cuda → 强制 GPU (CUDA)，compute_type={compute_type}")

    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except ValueError as e:
        logging.warning(f"{device} + {compute_type} 加载失败: {e}，回退尝试其他组合...")
        if device == "cuda":
            fallback_options = [
                ("cuda", "int8_float16"),
                ("cuda", "int8"),
                ("cpu", "int8"),
                ("cpu", "float32"),
            ]
        else:
            fallback_options = [
                ("cpu", "int8"),
                ("cpu", "float32"),
            ]
        model = None
        for dev, ct in fallback_options:
            try:
                model = WhisperModel(model_size, device=dev, compute_type=ct)
                logging.info(f"  回退成功: device={dev}, compute_type={ct}")
                break
            except Exception:
                continue
        if model is None:
            raise
    except Exception as e:
        logging.warning(f"加载失败: {e}，回退到 CPU float32")
        model = WhisperModel(model_size, device="cpu", compute_type="float32")

    logging.info(f"✅ 模型加载完成，开始转写音频...")
    start_time = time.time()

    segments, info = model.transcribe(
        str(audio_path),
        language=None,  # None = 自动检测语言，原声输出（不翻译）
        beam_size=5,
        vad_filter=True,        # 启用 VAD 过滤静音片段
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    text_parts = []
    for seg in segments:
        text_parts.append(seg.text.strip())

    elapsed = time.time() - start_time
    full_text = " ".join(text_parts)
    logging.info(f"✅ 本地 ASR 完成 ({elapsed:.1f}s)，转写文本长度: {len(full_text)} 字符")
    return full_text


async def transcribe_audio(audio_path: Path) -> str:
    """智能选择 ASR 模式进行语音转文字。

    优先级:
      1. 如果 ASR_API_KEY 不为空，使用 API 模式
      2. 否则使用本地 faster-whisper
    """
    if ASR_MODE == "api" or ASR_API_KEY:
        return await transcribe_audio_api(audio_path)
    else:
        return await transcribe_audio_local(audio_path)


# ============================================================
# 2. 调用 DeepSeek
# ============================================================
def _is_likely_chinese(text: str) -> bool:
    """判断文本是否以中文为主（中文字符占比 > 英文字母 + 数字）。"""
    if not text:
        return False
    # 统计中文字符
    cjk = sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')
    # 统计英文字母
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return cjk > latin


async def deepseek_summarize(text: str, mode: str = "summary") -> str:
    if not text:
        return "⚠️ 没有字幕内容，无法处理。"

    client = AsyncOpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url="https://api.deepseek.com"
    )

    # 原文模式：system prompt 也用英文，避免语言偏向
    is_original_mode = mode.endswith("_original")

    prompts = {
        "summary": "请用中文总结以下视频字幕的核心内容，约200字：",
        "summary_original": (
            "Summarize the core content of the following video subtitle in its ORIGINAL language "
            "(ORIGINAL language即字幕中占主导地位的语言). Output about 200 words："
        ),
        "bullet": "请用中文要点列表提炼以下视频字幕的关键信息：",
        "bullet_original": (
            "Extract key information from the following video subtitle as bullet points "
            "in its ORIGINAL language (ORIGINAL language即字幕中占主导地位的语言):"
        ),
    }
    system_prompt = prompts.get(mode, prompts["summary"])
    user_content = f"{system_prompt}\n\nSubtitle content:\n{text}"

    # ---- 判断是否为服务器忙/资源不足的错误 ----
    def _is_server_busy_error(e: Exception) -> bool:
        msg = str(e).lower()
        return any(kw in msg for kw in ["429", "503", "too many requests",
                                         "server is busy", "insufficient",
                                         "资源不足", "服务器忙", "rate limit"])

    # ---- 判断输出语言是否与输入匹配（仅用于原文模式） ----
    def _language_matches_input(input_text: str, output_text: str) -> bool:
        """检查输出语言是否与输入语言一致。"""
        input_is_zh = _is_likely_chinese(input_text)
        output_is_zh = _is_likely_chinese(output_text)
        return input_is_zh == output_is_zh

    async def _call_deepseek(model: str, reasoning: bool, temperature: float = 0.5) -> str:
        """底层调用 DeepSeek API。

        Args:
            model: 模型名称
            reasoning: 是否启用思考模式
            temperature: 温度参数（思考模式下无效）
        """
        kwargs = dict(
            model=model,
            messages=[
                {"role": "system", "content": "You are a professional video content assistant. Always output in the SAME LANGUAGE as the subtitle text." if is_original_mode else "你是一个专业的视频内容处理助手。"},
                {"role": "user", "content": user_content}
            ],
            max_tokens=2000,
        )
        if reasoning:
            kwargs["reasoning_effort"] = "medium"
        else:
            kwargs["temperature"] = temperature

        resp = await client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        result = msg.content.strip()
        if hasattr(msg, 'reasoning_content') and msg.reasoning_content:
            logging.debug(f"🧠 推理过程（前200字）: {msg.reasoning_content[:200]}...")
        return result

    # ========== 三级策略 ==========

    # 第1级: deepseek-v4-flash + 思考模式
    if DEEPSEEK_REASONING:
        try:
            logging.info("🧠 第1级: deepseek-v4-flash (思考模式)")
            result = await _call_deepseek("deepseek-v4-flash", reasoning=True)

            # 检查语言是否判断正确（仅对原文模式有意义）
            if is_original_mode and not _language_matches_input(text, result):
                logging.warning("⚠️ 思考模式语言判断有误 -> 升级到 deepseek-v4-pro")
                logging.info("🔝 第3级: deepseek-v4-pro (非思考模式, temperature=0.3)")
                result = await _call_deepseek("deepseek-v4-pro", reasoning=False, temperature=0.3)

            return result

        except Exception as e:
            if _is_server_busy_error(e):
                logging.warning(f"⚠️ 思考模式不可用（服务器忙）: {e}")
            else:
                logging.warning(f"⚠️ 思考模式调用失败: {e}")
            # 继续降级到第2级

    # 第2级: deepseek-v4-flash + 非思考模式
    try:
        logging.info("🔄 第2级: deepseek-v4-flash (非思考模式)")
        result = await _call_deepseek("deepseek-v4-flash", reasoning=False)

        # 检查语言（仅原文模式），如果还不对就升到 pro
        if is_original_mode and not _language_matches_input(text, result):
            logging.warning("⚠️ 非思考模式语言判断仍有误 -> 升级到 deepseek-v4-pro")
            logging.info("🔝 第3级: deepseek-v4-pro (非思考模式, temperature=0.3)")
            result = await _call_deepseek("deepseek-v4-pro", reasoning=False, temperature=0.3)

        return result

    except Exception as e:
        logging.warning(f"⚠️ v4-flash 非思考模式也失败: {e}")

    # 第3级: deepseek-v4-pro（终极方案）
    try:
        logging.info("🔝 第3级: deepseek-v4-pro (非思考模式, temperature=0.3)")
        return await _call_deepseek("deepseek-v4-pro", reasoning=False, temperature=0.3)
    except Exception as e:
        return f"❌ DeepSeek 全部失败: {e}"

# ============================================================
# 5. 主流程
# ============================================================
def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="B站视频字幕下载与 AI 摘要工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python caption_tool.py
  python caption_tool.py --bvid BV1xx411c7XU
  python caption_tool.py --force-whisper
  python caption_tool.py --force-whisper --model small
  python caption_tool.py --bvid BV1xx411c7XU --asr-api --api-key sk-xxx
        """,
    )
    parser.add_argument("--bvid", "-b", type=str, default=None,
                        help="视频 BVID（如 BV1xx411c7XU），默认读取 BILI_BVID 环境变量")
    parser.add_argument("--force-whisper", "-fw", action="store_true",
                        help="强制使用 Whisper ASR，跳过 CC 字幕直接下载音频转文字")
    parser.add_argument("--model", "-m", type=str, default=None,
                        # 实测时tiny的fast-whisper大模型有问题，会导致终端无法用print输出字符以及deepseek分析字幕失败，故去掉tiny选项
                        choices=["base", "small", "medium", "large-v3"],
                        help="Whisper 模型大小 (local 模式)，默认 base")
    parser.add_argument("--language", "-l", type=str, default=None,
                        help="语言代码 (zh/en/ja 等)，默认 zh")
    parser.add_argument("--device", "-d", type=str, default=None,
                        choices=["auto", "cuda", "cpu"],
                        help="推理设备，默认 auto (自动检测)")
    parser.add_argument("--asr-api", "-a", action="store_true",
                        help="使用 API 模式而非本地模型")
    parser.add_argument("--api-key", type=str, default=None,
                        help="Whisper API Key")
    parser.add_argument("--api-url", type=str, default=None,
                        help="Whisper API Base URL，默认 https://api.siliconflow.cn/v1")
    parser.add_argument("--api-model", type=str, default=None,
                        help="API 模型名（硅基流动: FunAudioLLM/SenseVoiceSmall; OpenAI: whisper-1）")
    parser.add_argument("--summary", "-S", action="store_true",
                        help="输出原文总结 +（非中文时）中文总结")
    parser.add_argument("--bullet", "-B", action="store_true",
                        help="输出原文要点列表 +（非中文时）中文要点列表")
    parser.add_argument("--original", "-O", action="store_true",
                        help="所有输出仅用字幕原文语言，不加中文版本")
    parser.add_argument("--reasoning", action="store_true", default=None,
                        help="启用 DeepSeek 思考模式 (默认通过环境变量 DEEPSEEK_REASONING 控制)")
    parser.add_argument("--no-reasoning", action="store_true", default=None,
                        help="禁用 DeepSeek 思考模式")
    return parser.parse_args()


async def main():
    args = parse_args()

    # 命令行参数覆盖环境变量（通过 os.environ 临时覆盖）
    bvid = args.bvid or os.getenv("BILI_BVID", "BV1xx411c7XU")
    if args.force_whisper:
        os.environ["FORCE_WHISPER"] = "true"
    if args.model:
        os.environ["ASR_MODEL"] = args.model
    if args.language:
        os.environ["ASR_LANGUAGE"] = args.language
    if args.device:
        os.environ["ASR_DEVICE"] = args.device
    if args.asr_api:
        os.environ["ASR_MODE"] = "api"
    if args.api_key:
        os.environ["ASR_API_KEY"] = args.api_key
    if args.api_url:
        os.environ["ASR_BASE_URL"] = args.api_url
    if args.api_model:
        os.environ["ASR_API_MODEL"] = args.api_model
    if args.reasoning:
        os.environ["DEEPSEEK_REASONING"] = "true"
    if args.no_reasoning:
        os.environ["DEEPSEEK_REASONING"] = "false"

    # 重新读取全局配置
    global BVID, FORCE_WHISPER, ASR_MODE, ASR_API_KEY, ASR_BASE_URL, ASR_API_MODEL, ASR_MODEL, ASR_LANGUAGE, ASR_DEVICE, DEEPSEEK_REASONING
    BVID = bvid
    FORCE_WHISPER = os.getenv("FORCE_WHISPER", "false").lower() == "true"
    ASR_MODE = os.getenv("ASR_MODE", "local")
    ASR_API_KEY = os.getenv("ASR_API_KEY", "")
    ASR_BASE_URL = os.getenv("ASR_BASE_URL", "https://api.siliconflow.cn/v1")
    ASR_API_MODEL = os.getenv("ASR_API_MODEL", "FunAudioLLM/SenseVoiceSmall")
    ASR_MODEL = os.getenv("ASR_MODEL", "base")
    ASR_LANGUAGE = os.getenv("ASR_LANGUAGE", "zh")
    ASR_DEVICE = os.getenv("ASR_DEVICE", "auto")
    DEEPSEEK_REASONING = os.getenv("DEEPSEEK_REASONING", "true").lower() == "true"

    if not await test_credential():
        print("Cookie 无效，程序终止。")
        return

    print(f"🚀 开始处理视频: {BVID}\n")

    # 决定是否走音频 ASR 流程
    if FORCE_WHISPER:
        print("⚡ --force-whisper 已启用，跳过 CC 字幕，直接下载音频转文字")
        subs = ""
    else:
        # 第一步：尝试获取 CC 字幕
        print("📖 尝试获取视频 CC 字幕...")
        subs = await get_subtitles(BVID)

    if not subs:
        print("⚠️ CC 字幕获取失败或无字幕，降级到音频下载 + ASR 转文字")
        print("\n🎵 步骤 A: 下载视频音频流...")
        audio_path = await download_audio(BVID)
        if not audio_path:
            print("❌ 音频下载失败，程序终止。")
            return

        print(f"\n🎤 步骤 B: 语音转文字 (ASR)...")
        if ASR_MODE == "api" or ASR_API_KEY:
            print(f"  模式: API ({ASR_BASE_URL})")
            print(f"  模型: {ASR_API_MODEL}")
        else:
            if ASR_DEVICE == "cpu":
                device_str = "CPU (强制)"
            else:
                try:
                    import ctranslate2
                    gpu_count = ctranslate2.get_cuda_device_count()
                    device_str = f"GPU (CUDA x{gpu_count})" if gpu_count > 0 else "CPU (未检测到GPU)"
                except Exception:
                    device_str = "CPU (未检测到GPU)"
            print(f"  模式: 本地 faster-whisper (模型: {ASR_MODEL}, 设备: {device_str})")
        subs = await transcribe_audio(audio_path)

        if not subs or subs.startswith("⚠️") or subs.startswith("❌"):
            print(f"❌ ASR 转写失败: {subs}")
            return

    # 显示处理后的字幕
    preview = subs[:300]
    # print(f"\n📝 字幕原文（前300字符）:\n{preview}...\n")
    print(f"\n📝 字幕原文:\n{subs}...\n")
    print(f"📊 全文字幕长度: {len(subs)} 字符")

    # 清理已下载的临时音频文件（ASR 完成后删除）
    if 'audio_path' in dir() and audio_path and audio_path.exists():
        try:
            audio_path.unlink()
            logging.info(f"🧹 已清理临时音频文件: {audio_path}")
        except Exception:
            pass

    # ---- 决定 DeepSeek 输出模式 ----
    is_chinese = _is_likely_chinese(subs)
    ds_modes = []  # (mode_key, label)

    if args.summary and args.bullet and args.original:
        # --summary --bullet --original: 原文总结 + 原文要点
        ds_modes = [
            ("summary_original", "📋 原文总结"),
            ("bullet_original", "📌 原文要点"),
        ]
    elif args.summary and args.bullet:
        # --summary --bullet: 原文总结 + 原文要点 +（非中文）中文总结 + 中文要点
        ds_modes = [
            ("summary_original", "📋 原文总结"),
            ("bullet_original", "📌 原文要点"),
        ]
        if not is_chinese:
            ds_modes += [
                ("summary", "📋 中文总结"),
                ("bullet", "📌 中文要点"),
            ]
    elif args.bullet and args.original:
        # --bullet --original: 仅原文要点
        ds_modes = [("bullet_original", "📌 原文要点")]
    elif args.summary and args.original:
        # --summary --original: 原文总结
        ds_modes = [("summary_original", "📋 原文总结")]
    elif args.summary:
        # --summary: 原文总结 +（非中文）中文总结
        ds_modes = [("summary_original", "📋 原文总结")]
        if not is_chinese:
            ds_modes.append(("summary", "📋 中文总结"))
    elif args.bullet:
        # --bullet: 原文要点 +（非中文）中文要点
        ds_modes = [("bullet_original", "📌 原文要点")]
        if not is_chinese:
            ds_modes.append(("bullet", "📌 中文要点"))
    elif args.original:
        # --original: 仅原文总结
        ds_modes = [("summary_original", "📋 原文总结")]
    else:
        # 默认：原文总结 + 原文要点 +（非中文）中文总结 + 中文要点
        ds_modes = [
            ("summary_original", "📋 原文总结"),
            ("bullet_original", "📌 原文要点"),
        ]
        if not is_chinese:
            ds_modes += [
                ("summary", "📋 中文总结"),
                ("bullet", "📌 中文要点"),
            ]

    print(f"\n🤖 正在调用 DeepSeek 生成摘要... (字幕语言: {'中文' if is_chinese else '非中文'})")
    for mode_key, label in ds_modes:
        result = await deepseek_summarize(subs, mode=mode_key)
        print(f"\n✨ {label}:\n{result}")
    print()

if __name__ == "__main__":
    asyncio.run(main())
