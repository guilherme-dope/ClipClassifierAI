"""
=============================================================
  SCRIPT 2 — GERADOR DE METADADOS
  v5 — llama3 (texto) para títulos baseados no áudio
       LLaVA (visão) como fallback quando não há fala
=============================================================
"""

import cv2
import base64
import requests
import shutil
import whisper
import re
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────
#  CONFIGURAÇÕES — EDITE AQUI
# ─────────────────────────────────────────
INPUT_FOLDER   = r"C:\Users\guimo\Desktop\pyshortvideo\videos_classificados\notagged"
OUTPUT_FOLDER  = r"C:\Users\guimo\Desktop\pyshortvideo\videos_finais\named"
CHANNEL_TYPE   = "frutinhas"    # "lifestyle" ou "frutinhas"
OLLAMA_URL     = "http://localhost:11434/api/generate"
TEXT_MODEL     = "llama3"       # para gerar título a partir do áudio
VISION_MODEL   = "llava-llama3" # fallback quando não há áudio
WHISPER_MODEL  = "small"
NUM_FRAMES     = 3
DEBUG          = True
# ─────────────────────────────────────────

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.MP4', '.MOV'}

# Persona e tom por tipo de canal
CHANNEL_PERSONAS = {
    "frutinhas": {
        "desc": "canal infantil de frutinhas animadas que falam e dão dicas de vida",
        "tone": "fofo, divertido, com emojis de frutas",
        "hashtags": "#frutinhas #infantil #dicasdefruta #desenho",
    },
    "lifestyle": {
        "desc": "canal de lifestyle e dicas de vida cotidiana",
        "tone": "moderno, inspirador, com emojis",
        "hashtags": "#lifestyle #dicas #rotina #viral",
    },
}


# ── Transcrição ───────────────────────────────────────────

def transcribe_audio(video_path: Path, model) -> str:
    try:
        result = model.transcribe(str(video_path), fp16=False, language=None)
        text   = result.get("text", "").strip()
        if DEBUG and text:
            preview = text[:100] + "..." if len(text) > 100 else text
            tqdm.write(f"   🎙️  Áudio: {preview}")
        return text
    except Exception as e:
        tqdm.write(f"   ⚠️  Erro no áudio: {e}")
        return ""


# ── Título via llama3 (texto) ─────────────────────────────

def generate_from_text(transcription: str, channel_type: str) -> str:
    """Usa llama3 para criar título e descrição a partir da transcrição."""
    persona = CHANNEL_PERSONAS.get(channel_type, CHANNEL_PERSONAS["lifestyle"])

    prompt = (
        f"You are a creative Brazilian social media writer for a {persona['desc']}.\n\n"
        f"Below is the AUDIO TRANSCRIPTION of a short video where a fruit character speaks:\n"
        f"\"\"\"\n{transcription[:500]}\n\"\"\"\n\n"
        f"Based on the message and story in this audio, write in PORTUGUESE (pt-BR):\n"
        f"- A creative, {persona['tone']} title (max 60 chars) that captures the MAIN IDEA or TIP of the video\n"
        f"- An engaging 2-sentence description with emojis and hashtags: {persona['hashtags']}\n\n"
        f"The title must reflect WHAT THE CHARACTER IS TALKING ABOUT, not just describe the character.\n\n"
        f"Respond ONLY in this exact format:\n"
        f"TITULO: [title here]\n"
        f"DESCRICAO: [description here]"
    )

    payload = {
        "model": TEXT_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.6, "num_predict": 200},
    }

    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        if DEBUG:
            tqdm.write(f"   🤖 llama3: {repr(raw)}")
        return raw
    except Exception as e:
        tqdm.write(f"   ⚠️  Erro llama3: {e}")
        return ""


# ── Título via LLaVA (visão) — fallback ──────────────────

def extract_key_frames_b64(video_path: Path, num_frames: int = 3):
    cap   = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out   = []
    if total == 0:
        cap.release()
        return out
    for i in range(num_frames):
        idx = int((i + 1) * total / (num_frames + 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (512, 288))
            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            out.append(base64.b64encode(buf).decode('utf-8'))
    cap.release()
    return out


def generate_from_vision(frames_b64: list, channel_type: str) -> str:
    """Usa LLaVA quando não há transcrição de áudio."""
    persona = CHANNEL_PERSONAS.get(channel_type, CHANNEL_PERSONAS["lifestyle"])
    prompt  = (
        f"You are a creative Brazilian social media writer for a {persona['desc']}.\n"
        f"Look at these video frames and write in PORTUGUESE (pt-BR):\n"
        f"Line 1: TITULO: [creative {persona['tone']} title, max 60 chars]\n"
        f"Line 2: DESCRICAO: [2 sentences with emojis, hashtags: {persona['hashtags']}]\n"
        f"Write ONLY those two lines."
    )
    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": frames_b64,
        "stream": False,
        "options": {"temperature": 0.6, "num_predict": 200},
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=180)
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        if DEBUG:
            tqdm.write(f"   👁️  llava: {repr(raw)}")
        return raw
    except Exception as e:
        return f"TITULO: Sem título\nDESCAO: Erro: {e}"


# ── Parsing ───────────────────────────────────────────────

def parse_metadata(raw: str, fallback_name: str):
    titulo    = None
    descricao = None

    for line in raw.splitlines():
        s = line.strip()
        u = s.upper()
        if re.match(r'^TITULO[:\-\s]', u) and not titulo:
            titulo    = re.split(r'[:\-]', s, maxsplit=1)[-1].strip()
        elif re.match(r'^DESCRI[ÇC][ÃA]O[:\-\s]', u) and not descricao:
            descricao = re.split(r'[:\-]', s, maxsplit=1)[-1].strip()

    if not titulo:
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        titulo    = lines[0] if lines else None
        descricao = lines[1] if len(lines) > 1 else descricao

    if not titulo:
        clean  = re.sub(r'[_\-][A-Za-z0-9\-_]{8,}$', '', fallback_name)
        titulo = clean.replace('_', ' ').strip().title() or fallback_name[:50]

    if not descricao:
        descricao = "Gerado automaticamente."

    titulo    = re.sub(r'^(titulo|título)[:\-\s]+',    '', titulo,    flags=re.IGNORECASE).strip()
    descricao = re.sub(r'^(descri[çc][ãa]o)[:\-\s]+', '', descricao, flags=re.IGNORECASE).strip()

    return titulo, descricao


# ── Utilitários ───────────────────────────────────────────

def check_ollama():
    try:
        requests.get("http://localhost:11434", timeout=5)
        return True
    except Exception:
        return False


# ── Main ──────────────────────────────────────────────────

def process_videos():
    input_path  = Path(INPUT_FOLDER)
    output_path = Path(OUTPUT_FOLDER)
    output_path.mkdir(parents=True, exist_ok=True)

    videos = [f for f in input_path.rglob('*') if f.suffix in VIDEO_EXTENSIONS]
    if not videos:
        print("❌ Nenhum vídeo encontrado.")
        return

    print(f"\n📹 {len(videos)} vídeos encontrados")
    print(f"🤖 Canal: {CHANNEL_TYPE.upper()} | Texto: {TEXT_MODEL} | Visão: {VISION_MODEL}")

    if not check_ollama():
        print("\n❌ Ollama não está rodando! Execute: ollama serve\n")
        return

    print("⏳ Carregando Whisper...")
    whisper_model = whisper.load_model(WHISPER_MODEL)
    print("✅ Tudo pronto!\n")

    success = errors = 0
    log_lines = []

    for i, video in enumerate(tqdm(videos, desc="Processando", unit="vídeo"), 1):
        folder_name  = f"video_{i:03d}"
        video_folder = output_path / folder_name
        video_folder.mkdir(exist_ok=True)

        tqdm.write(f"\n── {folder_name}: {video.name[:70]}")

        try:
            shutil.copy2(video, video_folder / video.name)

            # 1. Transcreve áudio
            transcription = transcribe_audio(video, whisper_model)

            # 2. Gera metadados
            if transcription and len(transcription) > 20:
                # Tem fala: usa llama3 (muito mais preciso)
                tqdm.write("   📝 Gerando com llama3 (áudio)...")
                raw = generate_from_text(transcription, CHANNEL_TYPE)
            else:
                # Sem fala: usa LLaVA (visão)
                tqdm.write("   👁️  Sem áudio — gerando com LLaVA (visual)...")
                frames = extract_key_frames_b64(video, NUM_FRAMES)
                raw    = generate_from_vision(frames, CHANNEL_TYPE) if frames else ""

            titulo, descricao = parse_metadata(raw, video.stem)

            # 3. Salva metadata.txt
            with open(video_folder / "metadata.txt", 'w', encoding='utf-8') as f:
                f.write(f"TITULO:\n{titulo}\n\n")
                f.write(f"DESCRICAO:\n{descricao}\n\n")
                f.write(f"TRANSCRICAO DO AUDIO:\n{transcription or '(sem áudio)'}\n\n")
                f.write(f"ARQUIVO ORIGINAL:\n{video.name}\n")

            tqdm.write(f"   ✅ {titulo}")
            log_lines.append(f"OK | {folder_name} | {titulo}")
            success += 1

        except Exception as e:
            errors += 1
            tqdm.write(f"   ❌ {e}")
            log_lines.append(f"ERRO | {folder_name} | {e}")
            with open(video_folder / "metadata.txt", 'w', encoding='utf-8') as f:
                f.write(f"TITULO:\n{video.stem}\n\nERRO:\n{e}\n")

    log_path = output_path.parent / 'log_namer.txt'
    log_path.write_text('\n'.join(log_lines), encoding='utf-8')

    print(f"""
══════════════════════════════════
  ✅ CONCLUÍDO!
  ✅ Sucesso → {success} vídeos
  ❌ Erros   → {errors} vídeos
  📄 Log     → {log_path}
  📂 Saída   → {output_path}
══════════════════════════════════
""")


if __name__ == '__main__':
    process_videos()