"""
=============================================================
  SCRIPT 1 — CLASSIFICADOR DE VÍDEOS
  Detecta @ em frames (OCR) e áudio (Whisper)
  Move para: videotagged/ ou notagged/
=============================================================
"""

import os
import re
import shutil
import cv2
import whisper
import easyocr
from pathlib import Path
from tqdm import tqdm

# ─────────────────────────────────────────
#  CONFIGURAÇÕES — EDITE AQUI
# ─────────────────────────────────────────
INPUT_FOLDER  = r"C:\Users\guimo\Desktop\pyshortvideo\Video Frutinhas"           # Pasta com seus vídeos
OUTPUT_BASE   = r"C:\Users\guimo\Desktop\pyshortvideo\videos_classificados"  # Pasta de saída
WHISPER_MODEL = "small"                     # tiny | small | medium | large
NUM_FRAMES    = 6                           # Frames analisados por vídeo
# ─────────────────────────────────────────

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.MP4', '.MOV'}


def extract_frames(video_path: Path, num_frames: int = 6):
    """Extrai frames igualmente espaçados do vídeo."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []

    if total == 0:
        cap.release()
        return frames

    indices = [int(i * total / num_frames) for i in range(num_frames)]
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames


def has_at_in_frames(frames, reader) -> bool:
    """Usa EasyOCR para detectar @ nos frames."""
    for frame in frames:
        try:
            results = reader.readtext(frame, detail=0)
            text = ' '.join(results)
            if re.search(r'@\w+', text):
                return True
        except Exception:
            continue
    return False


def has_at_in_audio(video_path: Path, model) -> bool:
    """Usa Whisper para transcrever o áudio e detectar menções de @."""
    try:
        result = model.transcribe(str(video_path), fp16=True)
        text = result.get('text', '').lower()
        # Detecta @ escrito ou falado como "arroba"
        if re.search(r'@\w+', text) or 'arroba' in text:
            return True
    except Exception as e:
        tqdm.write(f"   ⚠️  Erro no áudio de {video_path.name}: {e}")
    return False


def safe_copy(video: Path, dest_folder: Path):
    """Copia o vídeo evitando duplicatas de nome."""
    dest = dest_folder / video.name
    counter = 1
    while dest.exists():
        dest = dest_folder / f"{video.stem}_{counter}{video.suffix}"
        counter += 1
    shutil.copy2(video, dest)
    return dest


def classify_videos():
    input_path   = Path(INPUT_FOLDER)
    tagged_path  = Path(OUTPUT_BASE) / 'videotagged'
    notagged_path = Path(OUTPUT_BASE) / 'notagged'

    tagged_path.mkdir(parents=True, exist_ok=True)
    notagged_path.mkdir(parents=True, exist_ok=True)

    # Busca recursiva por vídeos
    videos = [f for f in input_path.rglob('*') if f.suffix in VIDEO_EXTENSIONS]

    if not videos:
        print("❌ Nenhum vídeo encontrado na pasta informada.")
        return

    print(f"\n📹 {len(videos)} vídeos encontrados")
    print("⏳ Carregando modelos (pode demorar na primeira vez)...")

    reader        = easyocr.Reader(['pt', 'en'], gpu=True)
    whisper_model = whisper.load_model(WHISPER_MODEL)

    print("✅ Modelos carregados!\n")

    tagged_count   = 0
    notagged_count = 0
    error_count    = 0

    log_lines = []

    for video in tqdm(videos, desc="Classificando", unit="vídeo"):
        try:
            frames  = extract_frames(video, NUM_FRAMES)
            has_tag = False

            if frames:
                has_tag = has_at_in_frames(frames, reader)

            if not has_tag:
                has_tag = has_at_in_audio(video, whisper_model)

            if has_tag:
                dest = safe_copy(video, tagged_path)
                tagged_count += 1
                status = "🏷️  TAGGED"
            else:
                dest = safe_copy(video, notagged_path)
                notagged_count += 1
                status = "✅ NOTAGGED"

            msg = f"{status} → {video.name}"
            tqdm.write(f"   {msg}")
            log_lines.append(msg)

        except Exception as e:
            error_count += 1
            msg = f"❌ ERRO    → {video.name}: {e}"
            tqdm.write(f"   {msg}")
            log_lines.append(msg)

    # Salva log
    log_path = Path(OUTPUT_BASE) / 'log_classificacao.txt'
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))

    print(f"""
══════════════════════════════════
  ✅ CLASSIFICAÇÃO CONCLUÍDA!
  🏷️  Com @tag  → {tagged_count} vídeos  (videotagged/)
  📂 Sem @tag  → {notagged_count} vídeos  (notagged/)
  ❌ Erros     → {error_count} vídeos
  📄 Log salvo → {log_path}
══════════════════════════════════
""")


if __name__ == '__main__':
    classify_videos()