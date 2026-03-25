#!/usr/bin/env python3
"""
Jarvis — Asistente de voz para Linux
Pipeline: openWakeWord → faster-whisper → claude CLI → piper TTS
"""

import os
import subprocess
import sys
import time
from pathlib import Path

import threading
import numpy as np
import sherpa_onnx
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
from pynput import keyboard

# ─── Configuración ────────────────────────────────────────────────────────────
SAMPLE_RATE      = 16000
CHUNK            = 1280          # 80ms requerido por openWakeWord
WAKE_THRESHOLD   = 0.5           # confianza mínima para activar
SILENCE_THRESH   = 0.015         # amplitud para detectar silencio
SILENCE_SECS     = 1.5           # segundos de silencio para terminar grabación
MAX_RECORD_SECS  = 30
WHISPER_MODEL_ID = "base"        # tiny | base | small | medium
CLAUDE_BIN       = "/home/g1/.local/bin/claude"

BASE_DIR    = Path(__file__).parent
MODELS_DIR  = BASE_DIR / "models"
VITS_DIR    = MODELS_DIR / "vits-es"

SYSTEM_PROMPT = (
    "Eres Jarvis, un asistente de voz que controla Linux Ubuntu 20.04. "
    "Tus respuestas serán leídas en voz alta: sé MUY conciso (máximo 2 oraciones). "
    "Tienes acceso completo al sistema: bash, archivos, terminales, sudo, cualquier cosa. "
    "Responde siempre en español. "
    "REGLA DE SEGURIDAD: si el comando requiere sudo, elimina datos o es destructivo, "
    "responde EXACTAMENTE así → CONFIRMAR: [descripción breve de lo que harás]. "
    "Para todo lo demás, ejecuta directamente y da una respuesta verbal breve de lo que hiciste."
)

# ─── TTS (sherpa-onnx VITS español, 100% offline) ────────────────────────────
_tts_engine: sherpa_onnx.OfflineTts | None = None

def init_tts() -> sherpa_onnx.OfflineTts:
    return sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(VITS_DIR / "es_ES-davefx-medium.onnx"),
                    lexicon="",
                    tokens=str(VITS_DIR / "tokens.txt"),
                    data_dir=str(VITS_DIR / "espeak-ng-data"),
                )
            ),
            rule_fsts="",
            max_num_sentences=1,
        )
    )

def speak(text: str) -> None:
    global _tts_engine
    print(f"\n💬 Jarvis: {text}")
    try:
        audio = _tts_engine.generate(text, sid=0, speed=1.0)
        sf.write("/tmp/jarvis_tts.wav", audio.samples, audio.sample_rate)
        subprocess.run(
            ["aplay", "-D", "plughw:1,0", "/tmp/jarvis_tts.wav"],
            stderr=subprocess.DEVNULL,
        )
    except Exception as e:
        print(f"  [TTS error: {e}]")


# ─── STT ──────────────────────────────────────────────────────────────────────
def transcribe(whisper: WhisperModel, audio: np.ndarray) -> str:
    segments, _ = whisper.transcribe(audio, language="es", vad_filter=True)
    return " ".join(s.text for s in segments).strip()


# ─── Claude Code CLI ──────────────────────────────────────────────────────────
def ask_claude(user_text: str, confirmed: bool = False) -> str:
    prompt = SYSTEM_PROMPT + "\n\nEl usuario dijo: " + user_text
    if confirmed:
        prompt += "\n\nEl usuario YA CONFIRMÓ la acción. Ejecuta sin pedir confirmación adicional."
    try:
        result = subprocess.run(
            [CLAUDE_BIN, "-p", prompt, "--dangerously-skip-permissions"],
            capture_output=True,
            text=True,
            timeout=300,
            env={**os.environ, "TERM": "dumb", "NO_COLOR": "1"},
        )
        return (result.stdout or result.stderr).strip()
    except subprocess.TimeoutExpired:
        return "El comando tardó demasiado, puede seguir ejecutándose en segundo plano."
    except Exception as e:
        return f"Error al contactar con Claude: {e}"


# ─── Audio ────────────────────────────────────────────────────────────────────
# VAD dinámico:
#   - Espera hasta detectar voz real (MIN_SPEECH_CHUNKS consecutivos)
#   - Una vez iniciado el habla, permite pausas cortas dentro de la oración
#   - Termina tras SILENCE_END_SECS de silencio después de que haya habido voz
MIN_SPEECH_CHUNKS  = 3     # ~240ms de voz para "arrancar"
SILENCE_MID_SECS   = 0.6   # pausa tolerable dentro de una oración
SILENCE_END_SECS   = 2.0   # silencio final para terminar el turno

def record_audio(max_secs: int = MAX_RECORD_SECS) -> np.ndarray | None:
    chunks:        list[np.ndarray] = []
    speech_chunks  = 0
    silence_chunks = 0
    speech_started = False

    silence_mid_n = int(SILENCE_MID_SECS * SAMPLE_RATE / CHUNK)
    silence_end_n = int(SILENCE_END_SECS * SAMPLE_RATE / CHUNK)
    max_chunks    = int(max_secs * SAMPLE_RATE / CHUNK)

    _hotkey_event.clear()  # resetear para detectar F9 como "cortar grabación"

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=CHUNK) as stream:
        for i in range(max_chunks):
            if _hotkey_event.is_set():  # F9 presionado → cortar grabación
                break
            data, _ = stream.read(CHUNK)
            flat = data.flatten()
            chunks.append(flat.copy())

            level   = np.abs(flat).mean()
            elapsed = i * CHUNK / SAMPLE_RATE
            is_voice = level > SILENCE_THRESH

            if is_voice:
                speech_chunks += 1
                silence_chunks = 0
                if speech_chunks >= MIN_SPEECH_CHUNKS:
                    speech_started = True
                bar = "█" * min(int(level * 300), 12)
                print(f"\r  🎙  {elapsed:.1f}s  [{bar:<12}] hablando...   ", end="", flush=True)
            else:
                silence_chunks += 1
                if speech_started:
                    remaining = max(0, silence_end_n - silence_chunks)
                    bar = "░" * min(remaining, 12)
                    print(f"\r  🎙  {elapsed:.1f}s  [{bar:<12}] escuchando... ", end="", flush=True)
                    if silence_chunks >= silence_end_n:
                        break
                else:
                    print(f"\r  🎙  {elapsed:.1f}s  [{'':<12}] esperando voz...", end="", flush=True)

    print()
    if not speech_started:
        return None
    return np.concatenate(chunks)


def confirm_by_voice(whisper: WhisperModel) -> bool:
    audio = record_audio(max_secs=6)
    if audio is None:
        return False
    text = transcribe(whisper, audio).lower()
    print(f"  [respuesta capturada: '{text}']")
    return any(w in text for w in [
        "sí", "si", "confirma", "ejecuta", "adelante", "dale", "yes", "ok", "hazlo"
    ])


# ─── Wake word ────────────────────────────────────────────────────────────────
def find_wakeword_model() -> str:
    # 1. Directorio local del proyecto
    local = MODELS_DIR / "hey_jarvis.onnx"
    if local.exists():
        return str(local)

    # 2. Cache de openwakeword (ubicaciones comunes)
    import glob
    cache_bases = [
        Path.home() / ".cache" / "openwakeword",
        Path.home() / ".local" / "share" / "openwakeword",
        Path.home() / "openwakeword_models",
    ]
    for base in cache_bases:
        if base.exists():
            matches = list(base.rglob("*jarvis*.onnx"))
            if matches:
                return str(matches[0])

    # 3. Búsqueda amplia como fallback
    matches = glob.glob(str(Path.home() / "**" / "*jarvis*.onnx"), recursive=True)
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Modelo hey_jarvis.onnx no encontrado.\n"
        "Ejecuta: bash install.sh"
    )


# ─── Utilidades ───────────────────────────────────────────────────────────────
def has_cuda() -> bool:
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


# ─── Hotkey F9 ────────────────────────────────────────────────────────────────
HOTKEY = keyboard.Key.f9   # cambia aquí si prefieres otra tecla

_hotkey_event = threading.Event()

def _on_press(key):
    if key == HOTKEY:
        _hotkey_event.set()

def wait_for_hotkey():
    """Bloquea hasta que se presione F9."""
    _hotkey_event.clear()
    _hotkey_event.wait()


# ─── Main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    print("═" * 50)
    print("  JARVIS — Asistente de voz Linux")
    print("═" * 50)

    # TTS
    print("\n[1/2] Cargando TTS (sherpa-onnx VITS)...")
    global _tts_engine
    _tts_engine = init_tts()

    # Whisper STT
    device  = "cuda" if has_cuda() else "cpu"
    print(f"[2/2] Cargando Whisper '{WHISPER_MODEL_ID}' en {device}...")
    whisper = WhisperModel(WHISPER_MODEL_ID, device=device, compute_type="int8")

    # Listener de teclado en hilo separado
    listener = keyboard.Listener(on_press=_on_press)
    listener.daemon = True
    listener.start()

    print("\n✓ Listo.")
    print("  Presiona F9 para hablar  |  Ctrl+C para salir\n")
    speak("Jarvis en línea. Presiona F9 para hablar.")

    # ── Loop principal ────────────────────────────────────────────────────────
    while True:
        print("⏳ Esperando F9...", end="\r", flush=True)
        wait_for_hotkey()
        print(" " * 30, end="\r")  # limpiar línea
        print("\n🟢 Activado")
        speak("Dime.")

        audio = record_audio()
        if audio is None:
            speak("No te escuché. Intenta de nuevo.")
            continue

        user_text = transcribe(whisper, audio)
        if not user_text:
            speak("No te entendí. Intenta de nuevo.")
            continue

        print(f"👤 Usuario: {user_text}")
        speak("Un momento.")

        response = ask_claude(user_text)
        if not response:
            speak("No obtuve respuesta.")
            continue

        print(f"🤖 Claude: {response[:400]}")

        # ── Confirmación de seguridad ─────────────────────────────────────────
        if response.upper().startswith("CONFIRMAR:"):
            plan = response[len("CONFIRMAR:"):].strip()
            speak(f"{plan}. ¿Confirmas?")

            if confirm_by_voice(whisper):
                speak("Ejecutando.")
                final = ask_claude(user_text, confirmed=True)
                speak(final)
            else:
                speak("Cancelado.")
        else:
            speak(response)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nJarvis detenido. Hasta luego.")
