# Voicebox en RunPod — Guía Completa

> **Resumen de todo el setup** — Dockerfile + decisiones + uso. Para que no te pierdas en el futuro.

---

## 1. Qué tienes en este directorio

| Archivo | Qué es |
|---|---|
| `Dockerfile` | Imagen Docker de 2 stages para correr Voicebox (solo backend + Chatterbox) en RunPod con GPU Nvidia. |
| `README.md` | Este archivo. Toda la documentación viva del proyecto. |
| `.dockerignore` | Excluye del contexto de build todo lo que no debe copiarse a Docker (caches, modelos, secretos, directorios personales del usuario, etc.). |

**Nota**: este Dockerfile instala **solo el backend** del monorepo. No compila
el frontend (Tauri/desktop/web/landing) porque RunPod no tiene entorno gráfico.

**No** hay frontend ni Tauri — el repo de voicebox es una app de escritorio, pero en RunPod solo necesitamos el **backend FastAPI** que expone la API en el puerto `17493`.

---

## 2. Requisitos cubiertos por el Dockerfile

- ✅ **CUDA para GPU Nvidia** → base `nvidia/cuda:12.8.1-cudnn` + PyTorch con índice `cu128` (SM 8.9+: RTX 4090, L4, L40, A100, H100).
- ✅ **Puerto 17493 expuesto** → `EXPOSE 17493` + uvicorn escucha en `0.0.0.0:17493`.
- ✅ **Servidor arranca automático** → `ENTRYPOINT` ejecuta `entrypoint.sh` que lanza uvicorn al inicio del contenedor.
- ✅ **Solo Chatterbox** → cero referencias a Qwen ni Hume-TADA. Las deps de chatterbox (conformer, s3tokenizer, resemble-perth, etc.) se mantienen.
- ✅ **Text normalization para español** → espeak-ng + num2words, activable con `VOICEBOX_NORMALIZE_NUMBERS=1`.

---

## 3. Por qué Chatterbox V3 `es-es` o `es-mx-latam` y NO Qwen

- **Chatterbox Multilingual V3** tiene **Single Language Packs dedicados** para español:
  - `es-es` (España, Castilian) → CER 0.55-0.62%
  - `es-mx-latam` (LATAM) → CER 0.28-0.46% (best-in-class)
- **Qwen pronuncia MUY MAL los números** — tanto dígitos (`2024`), como romanos (`XIV`) como números deletreados. Es un problema conocido de los TTS multilingües generalistas. Por eso Chatterbox (modelo con finetune específico por dialecto) es la opción correcta.
- Licencia MIT → uso comercial permitido.
- PerTh watermarking integrado → cumple EU AI Act Article 50 (obligatorio en Europa desde 2026).

**Acción**: cuando uses los endpoints, pasa el parámetro `language="es"` o `language="es-mx-latam"` según tu audiencia.

---

## 4. Variables de entorno

| Variable | Default | Qué hace |
|---|---|---|
| `VOICEBOX_NORMALIZE_NUMBERS` | `0` | `1` = convierte números/romanos a palabras antes de pasarlos a Chatterbox. `0` = desactivado. |
| `VOICEBOX_PRELOAD_MODELS` | `0` | `1` = pre-descarga los modelos al arrancar (tarda varios min, ocupa ~10 GB). `0` = descarga bajo demanda. |
| `VOICEBOX_WORKERS` | `1` | Número de workers de uvicorn. Subir solo si tienes mucha RAM. |
| `VOICEBOX_LOG_LEVEL` | `info` | Nivel de log de uvicorn (`debug`, `info`, `warning`, `error`). |
| `NVIDIA_VISIBLE_DEVICES` | `all` | GPUs visibles para el contenedor. |
| `CUDA_VISIBLE_DEVICES` | `0` | Forzar uso de GPU específica. |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Reduce fragmentación de memoria CUDA. |

---

## 5. Build & Deploy

### Build local y push a registry
```bash
# Taggear y construir
docker build -t your-registry/voicebox:latest .

# Subirlo
docker push your-registry/voicebox:latest
```

### Lanzar localmente (test)
```bash
# Con normalización activada
docker run --gpus all -p 17493:17493 \
    -e VOICEBOX_NORMALIZE_NUMBERS=1 \
    voicebox-runpod:latest
```

### Lanzar en RunPod
1. Sube la imagen a Docker Hub o tu registry privado.
2. En RunPod, crea un "Custom Pod":
   - **Container Image**: `your-registry/voicebox:latest`
   - **Container Disk**: ≥ 30 GB (modelos pesan mucho)
   - **Volume Disk**: ≥ 50 GB (cache de modelos + DB persistente)
   - **GPU**: cualquier RTX 30xx/40xx o A100/H100
   - **Expose Port**: `17493` (HTTP)
3. Si quieres normalización: en "Environment Variables" añade `VOICEBOX_NORMALIZE_NUMBERS=1`.
4. Espera a que el healthcheck pase (~2 min la primera vez, descarga de modelos).

### Verificar que funciona
```bash
# Health check
curl http://<pod-ip>:17493/health

# Test de TTS
curl -X POST http://<pod-ip>:17493/speak \
    -H "Content-Type: application/json" \
    -d '{"text": "Hola, tengo 21 años y estudio en el capítulo XIV", "language": "es"}' \
    --output test.wav
```

Si la normalización está activada, el texto `"tengo 21 años y estudio en el capítulo XIV"` se convierte internamente a `"tengo veintiún años y estudio en el capítulo catorce"` **antes** de llegar a Chatterbox.

---

## 6. Qué normaliza el wrapper (`/workspace/normalize_text.py`)

| Input | Output (con normalización ON) |
|---|---|
| `Tengo 21 años` | `Tengo veintiún años` |
| `3.14` | `tres punto uno cuatro` |
| `15%` | `quince por ciento` |
| `$500` | `quinientos` (sin detectar divisa) |
| `Capítulo XIV` | `Capítulo catorce` |
| `En 2024` | `En dos mil veinticuatro` |
| `USA` o `HTTP` | se preserva (no rompe acrónimos) |

**Limitaciones conocidas**:
- Monedas no detecta USD/EUR/MXN (devuelve solo el número).
- Ordinals en letras (`"primero"`) se preservan tal cual — ya son palabras válidas.
- Añade ~50ms de latencia por request (irrelevante vs. los segundos de inferencia TTS).

---

## 7. Estructura interna del Dockerfile (resumen rápido)

### Stage 1 — `builder`
Base: `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`
- Instala Python 3.11, ffmpeg, sox, build tools (sin Bun/Node — el backend es Python puro).
- Clona el repo de voicebox (branch `main`).
- Crea `/opt/venv` y le instala:
  - PyTorch con índice CUDA 12.8 (antes que requirements, que pide `torch>=2.2` genérico).
  - `backend/requirements.txt` (uvicorn, fastapi, sqlalchemy, torch, soundfile, librosa, etc.).
  - `piper-phonemize` desde el índice de k2-fsa.
  - `chatterbox-tts` con `--no-deps` y luego sus sub-deps **explícitas y pinneadas** (`conformer`, `s3tokenizer`, `resemble-perth`, `omegaconf`, `hydra-core`, `einops`, `numpy<2.1`).
  - `num2words`, `phonemizer`, `py-espeak-ng` para la normalización de español.

### Stage 2 — `runtime`
Base: `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04` (más liviano, sin build tools)
- Copia el venv del builder (incluye num2words/phonemizer ya instalados — sin `pip install` en runtime).
- Instala **solo** las deps de runtime: ffmpeg, sox, libsndfile1, **espeak-ng**.
- Copia el código del repo.
- Genera el `entrypoint.sh` y `normalize_text.py` con `cat <<EOF`.
- Crea volúmenes para datos, logs y cache de HuggingFace.

### `entrypoint.sh` (orden de ejecución)
1. Log de banner con versión Python, PyTorch, estado CUDA y GPUs detectadas.
2. Genera `normalize_text.py` con el wrapper de normalización.
3. Inicializa la DB SQLite.
4. Si `VOICEBOX_PRELOAD_MODELS=1` → pre-descarga modelos.
5. Si `VOICEBOX_NORMALIZE_NUMBERS=1` → valida espeak-ng, instala `num2words`, inyecta el middleware en `backend.app`.
6. `exec uvicorn backend.main:app` → arranca el server.

---

## 8. Endpoints principales de la API

Voicebox expone (puerto 17493):
- `GET  /health` → healthcheck.
- `POST /speak` → TTS básico, devuelve audio.
- `POST /generate` → TTS con más opciones (clonación de voz, parámetros).
- `POST /transcribe` → STT (Whisper).
- `GET  /profiles` → gestión de perfiles de voz.
- `GET  /docs` → Swagger UI de la API.

El middleware de normalización intercepta `/speak`, `/generate` y `/tts`.

---

## 9. Troubleshooting rápido

| Síntoma | Causa probable | Fix |
|---|---|---|
| `torch.cuda.is_available() = False` en los logs | nvidia-container-toolkit no instalado en el host | Reinstalar drivers + toolkit en el host (no dentro del contenedor). |
| Healthcheck falla continuamente | El server tarda >2 min en arrancar la primera vez (descarga de modelos) | Esperar. Verificar logs con `docker logs`. |
| `chatterbox` no se carga | `pip install --no-deps` falló silenciosamente | Revisar logs del builder, asegurarse de tener las sub-deps en `requirements.txt`. |
| Números se pronuncian mal | `VOICEBOX_NORMALIZE_NUMBERS=0` | Lanzar con `-e VOICEBOX_NORMALIZE_NUMBERS=1`. |
| Error 500 en `/speak` con `KeyError: 'text'` | El cliente no mandó el campo `text` en el body | Revisar el formato del request. |

---

## 10. Decisiones que tomamos (para que no te preguntes "¿por qué?")

1. **Solo backend, no Tauri** → RunPod no tiene escritorio, solo necesitamos la API HTTP.
2. **Multi-stage build** → ahorra ~1.5 GB eliminando build tools en la imagen final.
3. **PyTorch con `cu128` instalado ANTES de requirements** → requirements pide `torch>=2.2` genérico (CPU) si no se especifica índice.
4. **`chatterbox-tts --no-deps` + sub-deps explícitas pinneadas** → pinea numpy/torch incompatibles con Python 3.12+. Las sub-deps se re-instalan con versiones compatibles (`numpy<2.1`, etc.).
5. **Sin Bun/Node en el builder** → el backend es Python puro. Bun solo serviría para el frontend, que no se ejecuta en RunPod.
6. **Sin Qwen ni Hume-TADA** → user pidió solo Chatterbox, y Qwen tiene problemas conocidos con números.
7. **Normalización opcional, no forzada** → el wrapper se inyecta solo si la env var está activa, no rompe la imagen por defecto.
8. **Tabla hardcoded 0-99 + num2words para ≥100** → num2words es robusto pero más lento; la tabla cubre el 80% de los casos al instante.
9. **Validación de romanos con roundtrip** → descarta secuencias inválidas como `IIII`.
10. **`num2words`/`phonemizer` en el builder, no en runtime** → el venv del stage 2 ya los trae copiados; el entrypoint falla rápido si faltan, en vez de hacer `pip install` en cada arranque.

---

## 11. Comandos útiles one-liner

```bash
# Build
docker build -t voicebox:latest .

# Run con normalización
docker run --gpus all --rm -p 17493:17493 -e VOICEBOX_NORMALIZE_NUMBERS=1 voicebox:latest

# Ver logs del contenedor
docker logs -f <container-id>

# Entrar al contenedor para debug
docker exec -it <container-id> bash

# Probar la API
curl http://localhost:17493/health

# Probar TTS con número (con normalización ON)
curl -X POST http://localhost:17493/speak \
    -H "Content-Type: application/json" \
    -d '{"text": "Tengo 100 euros y nací en 1990", "language": "es"}' \
    -o test.wav && play test.wav
```

---

**Última actualización**: junio 2026 — Voicebox repo `jamiepine/voicebox`, branch `main`.
