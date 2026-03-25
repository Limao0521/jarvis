#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════════════
#  Jarvis — Script de instalación-1.0
#  Crea entorno conda 'jarvis' e instala todo lo necesario
# ═══════════════════════════════════════════════════════════════════════════════
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ok()   { echo -e "${GREEN}✓${NC} $1"; }
warn() { echo -e "${YELLOW}⚠${NC}  $1"; }
step() { echo -e "\n${YELLOW}[$1]${NC} $2"; }

echo "═══════════════════════════════════════════════════════════"
echo "  JARVIS — Instalación del Asistente de Voz Linux"
echo "═══════════════════════════════════════════════════════════"

# ── 1. Dependencias del sistema ───────────────────────────────────────────────
step "1/5" "Instalando dependencias del sistema (requiere sudo)..."
sudo apt-get update -qq
sudo apt-get install -y \
    portaudio19-dev \
    ffmpeg \
    alsa-utils \
    wget \
    curl
ok "Dependencias del sistema instaladas"

# ── 2. Entorno conda ──────────────────────────────────────────────────────────
step "2/5" "Creando entorno conda 'jarvis' (Python 3.11)..."
source ~/miniconda3/etc/profile.d/conda.sh

if conda env list | grep -q "^jarvis "; then
    warn "El entorno 'jarvis' ya existe, reutilizando."
else
    conda create -n jarvis python=3.11 -y
    ok "Entorno 'jarvis' creado"
fi

conda activate jarvis

# ── 3. Paquetes Python ────────────────────────────────────────────────────────
step "3/5" "Instalando paquetes Python..."

# CUDA toolkit para faster-whisper
pip install --upgrade pip -q

# Core
pip install \
    faster-whisper \
    openwakeword \
    sounddevice \
    soundfile \
    numpy \
    piper-tts

ok "Paquetes Python instalados"

# ── 4. Modelo hey_jarvis ──────────────────────────────────────────────────────
step "4/5" "Descargando modelo wake word (hey_jarvis)..."
mkdir -p models

python3 - <<'PYEOF'
import sys
from pathlib import Path

models_dir = Path("models")

# Intentar descargar via openwakeword
try:
    from openwakeword.utils import download_models
    print("  Descargando modelos de openwakeword...")
    download_models()
    print("  Descarga completada.")
except Exception as e:
    print(f"  Aviso: {e}")

# Buscar hey_jarvis en ubicaciones conocidas y copiarlo al proyecto
import glob, shutil, os

search_patterns = [
    str(Path.home() / ".cache" / "openwakeword" / "**" / "*jarvis*.onnx"),
    str(Path.home() / ".local" / "share" / "openwakeword" / "**" / "*jarvis*.onnx"),
    str(Path.home() / "**" / "*jarvis*.onnx"),
]

found = None
for pattern in search_patterns:
    matches = glob.glob(pattern, recursive=True)
    if matches:
        found = matches[0]
        break

if found:
    dest = models_dir / "hey_jarvis.onnx"
    shutil.copy(found, dest)
    print(f"  ✓ Modelo copiado: {found} → {dest}")
else:
    print("  Modelo hey_jarvis no encontrado en cache, intentando descarga directa...")
    try:
        import urllib.request
        # openWakeWord GitHub releases
        url = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.0/hey_jarvis_v0.1.onnx"
        dest = models_dir / "hey_jarvis.onnx"
        urllib.request.urlretrieve(url, dest)
        print(f"  ✓ Descargado directamente en {dest}")
    except Exception as e2:
        print(f"  ERROR: No se pudo obtener el modelo hey_jarvis: {e2}")
        print("  El script intentará encontrarlo al iniciar.")
        sys.exit(0)
PYEOF

ok "Modelo wake word listo"

# ── 5. Voz española para Piper ────────────────────────────────────────────────
step "5/5" "Descargando voz española para Piper TTS..."
mkdir -p voices

python3 - <<'PYEOF'
from pathlib import Path
import urllib.request, sys

voices_dir = Path("voices")
voice_name = "es_ES-mls_10246-low"
base_url   = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/es/es_ES/mls_10246/low"

for ext in [".onnx", ".onnx.json"]:
    dest = voices_dir / f"{voice_name}{ext}"
    if dest.exists():
        print(f"  ✓ Ya existe: {dest}")
        continue
    url = f"{base_url}/{voice_name}{ext}"
    print(f"  Descargando {voice_name}{ext}...")
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  ✓ Guardado en {dest}")
    except Exception as e:
        print(f"  ERROR descargando {url}: {e}")
        sys.exit(1)
PYEOF

ok "Voz española lista"

# ── Resumen ───────────────────────────────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════"
echo -e "${GREEN}  ✓ Instalación completada${NC}"
echo "═══════════════════════════════════════════════════════════"
echo ""
echo "  Para iniciar Jarvis:"
echo -e "    ${YELLOW}bash start.sh${NC}"
echo ""
echo "  Di 'Hey Jarvis' para activar."
echo ""
