# syntax=docker/dockerfile:1
#
# Two images from one file, built and wired together by docker-compose.yml:
#
#   api  FastAPI and the pipeline, on :8000
#   web  the Next.js wizard, job board and results, on :3000
#
#   docker compose up --build
#
# Mock mode by default, the same as a bare checkout: nothing is spent unless .env
# says AD_PROVIDER_MODE=live. .env is never copied into an image (.dockerignore
# keeps it out); compose hands it to the api container at run time.

# --- api ---------------------------------------------------------------------

FROM python:3.13-slim AS api

# ffmpeg makes the mock renderer write H.264 MP4 like the paid clips instead of
# falling back to GIF — see "Environment constraints" in the README.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Dependencies before source, read out of pyproject.toml so the list is not kept
# twice, and so a source edit does not reinstall them. OpenCV comes from the
# `intake` extra for face detection; rembg is left out, as it is on the laptop,
# and intake falls back to its flood-fill cutout.
COPY pyproject.toml ./
RUN python - > /tmp/requirements.txt <<'EOF'
import tomllib
project = tomllib.load(open("pyproject.toml", "rb"))["project"]
intake = project["optional-dependencies"]["intake"]
print("\n".join(project["dependencies"] + [d for d in intake if d.startswith("opencv")]))
EOF
RUN pip install -r /tmp/requirements.txt

COPY packages ./packages
COPY services ./services
COPY scripts ./scripts
COPY fixtures ./fixtures
# Editable rather than a wheel: the API serves dev.html and annotate.html from
# next to its modules, and a wheel would leave them behind.
RUN pip install --no-deps -e . && mkdir -p /app/data

EXPOSE 8000
CMD ["uvicorn", "adapi.main:app", "--host", "0.0.0.0", "--port", "8000"]

# --- web ---------------------------------------------------------------------

FROM node:22-slim AS web

ENV NEXT_TELEMETRY_DISABLED=1
RUN npm install -g pnpm@10.24.0

WORKDIR /app

COPY apps/web/package.json apps/web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

# The landing page is prerendered, so public/showcase/ is read here, at build
# time: put the showcase in place (scripts/build_showcase.py) before building, or
# the image bakes in the abstract fallback. The browser calls the API at
# http://localhost:8000, the default in lib/api.ts, which compose publishes.
COPY apps/web ./
RUN pnpm build

EXPOSE 3000
CMD ["pnpm", "start"]
