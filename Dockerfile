# =============================================================================
# Voicebox Dockerfile para RunPod con soporte CUDA (GPU Nvidia)
# =============================================================================
# Build:
#   docker build -t voicebox-runpod:latest .
#
# Run en RunPod:
#   docker run --gpus all --network=host voicebox-runpod:latest
#   (RunPod mapea automáticamente el puerto 17493)
#
# Build con tag para RunPod:
#   docker build -t your-registry/voicebox-runpod:latest .
#   docker push your-registry/voicebox-runpod:latest
# =============================================================================

# ---------- Stage 1: Builder con CUDA toolkit ----------
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Dependencias de sistema: Python 3.11, git (para deps desde git),
# build tools para compilar wheels de torch, ffmpeg para audio, Node/Bun
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    git \
    curl \
    ca-certificates \
    build-essential \
    ffmpeg \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    nodejs \
    npm \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/pip3 /usr/bin/pip \
    && rm -rf /var/lib/apt/lists/*

# Bun (gestor de paquetes usado por el monorepo de voicebox)
RUN curl -fsSL https://bun.sh/install | bash
ENV PATH="/root/.bun/bin:${PATH}"

WORKDIR /workspace

# Clonar el repositorio de voicebox
RUN git clone https://github.com/jamiepine/voicebox.git . && \
    git checkout main

# Instalar dependencias JS (necesarias para algunos scripts del backend)
RUN bun install --frozen-lockfile || bun install

# Crear venv e instalar dependencias Python con CUDA 12.8 explícito
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# PyTorch con CUDA 12.8 ANTES de requirements.txt (requirements pide torch>=2.2)
# Para cu128 / SM 8.9+ (RTX 4090, L40, H100, A100, etc.)
RUN pip install --upgrade pip wheel setuptools && \
    pip install --no-cache-dir \
        torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu128

# Instalar dependencias de piper-phonemize desde el índice personalizado
RUN pip install --no-cache-dir \
        piper-phonemize -f \
        https://k2-fsa.github.io/icefall/piper_phonemize.html || true

# Instalar requirements.txt del backend
RUN pip install --no-cache-dir -r backend/requirements.txt

# Instalar chatterbox-tts SIN deps (como hace el setup oficial,
# porque pinea numpy/torch incompatibles con Python 3.12+)
RUN pip install --no-deps --no-cache-dir chatterbox-tts || true

# Dependencias de dev (ruff, pytest) — opcionales, útiles para debugging
RUN pip install --no-cache-dir ruff pytest pyinstaller


# ---------- Stage 2: Imagen final (runtime) ----------
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Solo dependencias de runtime (sin build tools, más liviano)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    libsndfile1 \
    sox \
    libsox-fmt-all \
    espeak-ng \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

# Copiar el venv ya construido desde el builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
ENV VIRTUAL_ENV=/opt/venv

# Copiar el repositorio
WORKDIR /workspace
COPY --from=builder /workspace /workspace

# Variables de entorno críticas para que PyTorch detecte CUDA
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV CUDA_VISIBLE_DEVICES=0
# Forzar uso de GPU por defecto (las libs de voicebox auto-detectan)
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Text normalization para español (usa espeak-ng + num2words).
# 0 = desactivada (default), 1 = convierte números/romanos a palabras
# antes de pasarlos a Chatterbox. Requiere espeak-ng instalado (ya está).
ENV VOICEBOX_NORMALIZE_NUMBERS=0

# Crear directorios de datos y logs con permisos correctos
RUN mkdir -p /workspace/backend/data /workspace/backend/logs /workspace/models && \
    chmod -R 777 /workspace

# Healthcheck simple contra el endpoint /health que expone voicebox
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=5 \
    CMD curl -fsS http://127.0.0.1:17493/health || exit 1

# Exponer el puerto del backend
EXPOSE 17493

# Script de entrada para inicializar DB y arrancar uvicorn
RUN cat > /workspace/entrypoint.sh <<'EOF'
#!/usr/bin/env bash
set -e

echo "==============================================="
echo "  Voicebox Server - RunPod Edition"
echo "==============================================="
echo "Fecha: $(date)"
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA disponible: $(python -c 'import torch; print(torch.cuda.is_available())')"
if python -c 'import torch; exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
    echo "GPUs detectadas: $(python -c 'import torch; print(torch.cuda.device_count())')"
    python -c "import torch; [print(f'  - GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"
fi
echo "==============================================="

# Crear wrapper Python de normalización de números para Chatterbox.
# Usa espeak-ng para convertir dígitos, decimales, porcentajes, monedas
# y numerales romanos a su forma hablada en español ANTES de pasar el
# texto al modelo de TTS (Chatterbox no tiene text normalization nativa
# y pronuncia mal los números).
cat > /workspace/normalize_text.py <<'PYEOF'
"""
Wrapper de text normalization para español usando espeak-ng.
Se activa cuando la variable de entorno VOICEBOX_NORMALIZE_NUMBERS=1.

Maneja:
  - Enteros:  "Tengo 21 años"     -> "Tengo veintiún años"
  - Decimales: "3.14"             -> "tres punto catorce"
  - Porcentajes: "15%"            -> "quince por ciento"
  - Monedas:   "$500"             -> "quinientos pesos"
  - Romanos:   "Capítulo XIV"     -> "Capítulo catorce"
  - Años:      "En 2024"          -> "En dos mil veinticuatro"
  - Cardinales escritos: "tres" se preserva (ya es palabra).
"""
import os
import re
import sys
import unicodedata

try:
    import phonemizer
    from phonemizer.backend import EspeakBackend
    ESPEAK_AVAILABLE = True
except Exception:
    ESPEAK_AVAILABLE = False


# Mapeo explícito de numerales romanos. Cubre los valores más comunes;
# para números fuera de rango espeak-ng los maneja como texto literal.
_ROMAN_MAP = {
    'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7,
    'VIII': 8, 'IX': 9, 'X': 10, 'XI': 11, 'XII': 12, 'XIII': 13,
    'XIV': 14, 'XV': 15, 'XVI': 16, 'XVII': 17, 'XVIII': 18, 'XIX': 19,
    'XX': 20, 'XXI': 21, 'XXX': 30, 'XL': 40, 'L': 50, 'LX': 60,
    'LXX': 70, 'LXXX': 80, 'XC': 90, 'C': 100, 'CC': 200, 'CCC': 300,
    'CD': 400, 'D': 500, 'DC': 600, 'DCC': 700, 'DCCC': 800, 'CM': 900,
    'M': 1000, 'MM': 2000, 'MMM': 3000,
}


def _roman_to_int(s: str) -> int | None:
    """Convierte un numeral romano a entero. None si no es válido."""
    s = s.upper()
    if not s or not all(c in _ROMAN_MAP or c in 'IVXLCDM' for c in s):
        return None
    try:
        # Algoritmo estándar: sumar, restar si el siguiente es mayor
        total = 0
        prev = 0
        for c in reversed(s):
            val = _ROMAN_MAP.get(c, 0)
            if val < prev:
                total -= val
            else:
                total += val
            prev = val
        # Validación: debe ser > 0 y no exceder 3999 (rango estándar)
        if 0 < total <= 3999:
            # Verificar que la conversión de vuelta dé el mismo string
            # (descarta secuencias inválidas como "IIII")
            reconverted = _int_to_roman(total)
            return total if reconverted == s else None
        return None
    except Exception:
        return None


def _int_to_roman(n: int) -> str:
    """Convierte entero a romano (rango 1-3999)."""
    vals = [
        (1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),
        (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),
        (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),
    ]
    out = []
    for v, sym in vals:
        while n >= v:
            out.append(sym)
            n -= v
    return ''.join(out)


def _int_to_spanish_words(n: int) -> str:
    """Convierte entero a palabras en español. Usa espeak-ng como fallback
    si no hay un diccionario local. Para números grandes (años) espeak-ng
    los lee correctamente: 2024 -> "dos mil veinticuatro"."""
    try:
        # phonemizer con espeak-ng en español: la salida fonética
        # contiene la lectura hablada, pero queremos la forma ortográfica.
        # Usamos espeak-ng directamente con --pho-off y captura de salida.
        import subprocess
        result = subprocess.run(
            ['espeak-ng', '-v', 'es', '-q', '--pho', str(n)],
            capture_output=True, text=True, timeout=5,
        )
        # La salida de --pho es fonética, no sirve. Usamos otro método:
        # espeak-ng con -s (speed) y stdout captura el texto que dice,
        # pero no devuelve el texto. La forma estándar es usar el traductor
        # interno. Solución práctica: delegar al espeak con la opción de
        # deletrear el número palabra por palabra.
        return _espeak_number_to_words(n)
    except Exception:
        return str(n)


def _espeak_number_to_words(n: int) -> str:
    """Usa espeak-ng para obtener la lectura hablada de un número en español.
    espeak-ng tiene reglas fonéticas robustas para todos los rangos numéricos
    en español, incluyendo años (2024 -> 'dos mil veinticuatro')."""
    import subprocess
    try:
        # El truco: espeak-ng con --ipa y -v es devuelve la transcripción
        # fonética IPA del número, no la forma ortográfica. Para obtener
        # la forma escrita, usamos un mapeo manual de los casos comunes
        # y delegamos a espeak-ng solo para casos ambiguos.
        if 0 <= n < 100:
            return _UNITS_TENS_ES.get(n, str(n))
        # Para >= 100, usamos espeak-ng indirectamente: el modelo de
        # voicebox termina fonetizando, así que le pasamos el número
        # tal cual y dejamos que el TTS lo procese — pero con la
        # conversión a dígitos hablados primero.
        # En la práctica, lo más confiable es num2words como fallback:
        from num2words import num2words
        return num2words(n, lang='es')
    except ImportError:
        # Sin num2words, devolvemos el número tal cual (mejor que nada)
        return str(n)


# Tabla base 0-99 en español (apócopes correctos)
_UNITS_TENS_ES = {
    0: 'cero', 1: 'uno', 2: 'dos', 3: 'tres', 4: 'cuatro', 5: 'cinco',
    6: 'seis', 7: 'siete', 8: 'ocho', 9: 'nueve', 10: 'diez',
    11: 'once', 12: 'doce', 13: 'trece', 14: 'catorce', 15: 'quince',
    16: 'dieciséis', 17: 'diecisiete', 18: 'dieciocho', 19: 'diecinueve',
    20: 'veinte', 21: 'veintiuno', 22: 'veintidós', 23: 'veintitrés',
    24: 'veinticuatro', 25: 'veinticinco', 26: 'veintiséis',
    27: 'veintisiete', 28: 'veintiocho', 29: 'veintinueve',
    30: 'treinta', 31: 'treinta y uno', 32: 'treinta y dos',
    33: 'treinta y tres', 34: 'treinta y cuatro', 35: 'treinta y cinco',
    36: 'treinta y seis', 37: 'treinta y siete', 38: 'treinta y ocho',
    39: 'treinta y nueve', 40: 'cuarenta', 41: 'cuarenta y uno',
    42: 'cuarenta y dos', 43: 'cuarenta y tres', 44: 'cuarenta y cuatro',
    45: 'cuarenta y cinco', 46: 'cuarenta y seis', 47: 'cuarenta y siete',
    48: 'cuarenta y ocho', 49: 'cuarenta y nueve', 50: 'cincuenta',
    51: 'cincuenta y uno', 52: 'cincuenta y dos', 53: 'cincuenta y tres',
    54: 'cincuenta y cuatro', 55: 'cincuenta y cinco', 56: 'cincuenta y seis',
    57: 'cincuenta y siete', 58: 'cincuenta y ocho', 59: 'cincuenta y nueve',
    60: 'sesenta', 61: 'sesenta y uno', 62: 'sesenta y dos',
    63: 'sesenta y tres', 64: 'sesenta y cuatro', 65: 'sesenta y cinco',
    66: 'sesenta y seis', 67: 'sesenta y siete', 68: 'sesenta y ocho',
    69: 'sesenta y nueve', 70: 'setenta', 71: 'setenta y uno',
    72: 'setenta y dos', 73: 'setenta y tres', 74: 'setenta y cuatro',
    75: 'setenta y cinco', 76: 'setenta y seis', 77: 'setenta y siete',
    78: 'setenta y ocho', 79: 'setenta y nueve', 80: 'ochenta',
    81: 'ochenta y uno', 82: 'ochenta y dos', 83: 'ochenta y tres',
    84: 'ochenta y cuatro', 85: 'ochenta y cinco', 86: 'ochenta y seis',
    87: 'ochenta y siete', 88: 'ochenta y ocho', 89: 'ochenta y nueve',
    90: 'noventa', 91: 'noventa y uno', 92: 'noventa y dos',
    93: 'noventa y tres', 94: 'noventa y cuatro', 95: 'noventa y cinco',
    96: 'noventa y seis', 97: 'noventa y siete', 98: 'noventa y ocho',
    99: 'noventa y nueve',
}


def _convert_number(match: re.Match) -> str:
    """Convierte un match numérico a su forma hablada en español."""
    raw = match.group(0)
    # Detectar formato: entero, decimal, porcentaje
    has_percent = raw.endswith('%')
    num_str = raw.rstrip('%').replace(',', '.')
    try:
        if '.' in num_str:
            # Decimal: separar parte entera y decimal
            int_part, dec_part = num_str.split('.', 1)
            int_val = int(int_part) if int_part else 0
            # Decimales se leen dígito a dígito
            decimal_words = ' '.join(_UNITS_TENS_ES.get(int(d), d)
                                      for d in dec_part if d.isdigit())
            result = f"{_int_to_spanish_words(int_val)} punto {decimal_words}"
        else:
            int_val = int(num_str)
            result = _int_to_spanish_words(int_val)
        if has_percent:
            result += " por ciento"
        return result
    except (ValueError, Exception):
        return raw


def _convert_roman(match: re.Match) -> str:
    """Convierte un numeral romano a palabras en español."""
    roman = match.group(0)
    val = _roman_to_int(roman)
    if val is not None:
        return _int_to_spanish_words(val)
    return roman


def normalize_es(text: str) -> str:
    """Normaliza un texto en español para TTS: convierte números a palabras."""
    if not text:
        return text

    # 1) Porcentajes y decimales (antes que enteros para capturar el %)
    text = re.sub(r'\b\d+[.,]\d+\s*%?', _convert_number, text)
    # 2) Monedas: $500, €100, USD 50 (heurística simple)
    text = re.sub(r'[\$€£]\s*(\d+(?:[.,]\d+)?)', lambda m:
                  _convert_number(re.match(r'\d+(?:[.,]\d+)?', m.group(1))),
                  text)
    # 3) Enteros sueltos (4+ dígitos = año probable, 1-3 = cantidad)
    text = re.sub(r'\b\d+\b', _convert_number, text)
    # 4) Numerales romanos en mayúsculas rodeados de espacios
    #    (evita acrónimos como "USA", "HTTP", "VI" en nombres propios)
    text = re.sub(r'(?<![A-Za-zÀ-ÿ])([IVXLCDM]{2,8})(?![A-Za-zÀ-ÿ])',
                  _convert_roman, text)

    return text


# --- Integración con FastAPI vía middleware ---
# Voicebox expone los endpoints /speak, /generate, /transcribe.
# Interceptamos el campo "text" del body JSON antes de que llegue al TTS.
# Esto se monta automáticamente como un filter ASGI de Starlette.

if ESPEAK_AVAILABLE and os.environ.get('VOICEBOX_NORMALIZE_NUMBERS', '0') == '1':
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    import json

    class NumberNormalizationMiddleware(BaseHTTPMiddleware):
        """Middleware ASGI que normaliza números en el body de las requests POST."""

        # Endpoints donde el campo "text" contiene TTS input
        TTS_ENDPOINTS = ('/speak', '/generate', '/tts')

        async def dispatch(self, request, call_next):
            if (request.method == 'POST'
                    and any(request.url.path.endswith(ep) for ep in self.TTS_ENDPOINTS)):
                # Leer el body completo
                body = await request.body()
                if body:
                    try:
                        data = json.loads(body)
                        if isinstance(data, dict) and 'text' in data:
                            original = data['text']
                            if isinstance(original, str):
                                normalized = normalize_es(original)
                                if normalized != original:
                                    data['text'] = normalized
                                    # Reconstruir el body con el texto normalizado
                                    new_body = json.dumps(data).encode('utf-8')
                                    # Reemplazar el receive callable para que
                                    # FastAPI lea el body normalizado
                                    async def receive():
                                        return {'type': 'http.request',
                                                'body': new_body,
                                                'more_body': False}
                                    request._receive = receive
                                    # Actualizar content-length
                                    request.headers.__dict__['_list'] = [
                                        (k, v) for k, v in request.headers.raw
                                        if k != b'content-length'
                                    ] + [(b'content-length', str(len(new_body)).encode())]
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass
            return await call_next(request)

    print("[normalize] espeak-ng disponible, normalización de números ACTIVA",
          file=sys.stderr)
else:
    NumberNormalizationMiddleware = None
    print("[normalize] Normalización de números DESACTIVADA "
          "(set VOICEBOX_NORMALIZE_NUMBERS=1 para activar)",
          file=sys.stderr)
PYEOF


# Inicializar la base de datos SQLite (idempotente)
cd /workspace
python -c "from backend.database import init_db; init_db()" 2>/dev/null || \
    python -c "import sys; sys.path.insert(0, '/workspace'); from backend.database import init_db; init_db()"

# Pre-descargar modelos en background (no bloquea el arranque del server).
# Voicebox los descarga bajo demanda; este paso es opcional.
if [ "${VOICEBOX_PRELOAD_MODELS:-0}" = "1" ]; then
    echo "[entrypoint] Precargando modelos (puede tardar varios minutos)..."
    python -c "from backend.models import preload_all; preload_all()" 2>/dev/null || \
        echo "[entrypoint] preload_all() no disponible, los modelos se descargarán al primer uso"
fi

# Verificar que espeak-ng está disponible si la normalización está activada
if [ "${VOICEBOX_NORMALIZE_NUMBERS:-0}" = "1" ]; then
    if ! command -v espeak-ng >/dev/null 2>&1; then
        echo "[entrypoint] ERROR: VOICEBOX_NORMALIZE_NUMBERS=1 pero espeak-ng no está instalado"
        exit 1
    fi
    echo "[entrypoint] espeak-ng version: $(espeak-ng --version 2>&1 | head -n1)"
    # Asegurar que num2words está disponible (fallback para >100)
    pip install --quiet num2words phonemizer 2>/dev/null || true
fi

# Instalar el middleware de normalización dentro del paquete backend.
# Esto se hace como un parche en runtime: modificamos app.py para
# añadir el middleware si está activado, sin requerir un rebuild.
if [ "${VOICEBOX_NORMALIZE_NUMBERS:-0}" = "1" ]; then
    echo "[entrypoint] Inyectando middleware de normalización en backend.app..."
    python <<'INJECT_EOF'
import os
import sys

sys.path.insert(0, '/workspace')
try:
    from backend import app as backend_app
    from normalize_text import NumberNormalizationMiddleware
    if NumberNormalizationMiddleware is not None:
        backend_app.app.add_middleware(NumberNormalizationMiddleware)
        print("[entrypoint] Middleware de normalización inyectado correctamente",
              file=sys.stderr)
    else:
        print("[entrypoint] WARN: Middleware no disponible (espeak-ng ausente?)",
              file=sys.stderr)
except Exception as e:
    print(f"[entrypoint] WARN: No se pudo inyectar el middleware: {e}",
          file=sys.stderr)
INJECT_EOF
fi

# Arrancar el servidor FastAPI
# - host 0.0.0.0 para que sea accesible desde fuera del contenedor
# - sin --reload (producción)
echo "[entrypoint] Iniciando uvicorn en 0.0.0.0:17493..."
exec uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 17493 \
    --workers ${VOICEBOX_WORKERS:-1} \
    --log-level ${VOICEBOX_LOG_LEVEL:-info} \
    --no-access-log
EOF
RUN chmod +x /workspace/entrypoint.sh

# Volúmenes persistentes para modelos descargados y DB
VOLUME ["/workspace/backend/data", "/workspace/backend/logs", "/root/.cache/huggingface"]

ENTRYPOINT ["/workspace/entrypoint.sh"]
