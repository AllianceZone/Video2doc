# Build context is the REPOSITORY ROOT (see docker-compose.yml), not video2notes/,
# so the shared v2d-core package under packages/core is available to COPY.
FROM python:3.11-slim

# ffmpeg is required by the pipeline (frame extraction, audio extraction/clips);
# libgl1/libglib2.0-0 are needed by opencv-python-headless at import time.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The shared pipeline library. requirements.txt installs it with `-e ../packages/core`
# (resolves to /packages/core from /app), so it must be present before pip runs.
COPY packages/core /packages/core

COPY video2notes/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY video2notes/ /app/

# Keep /app importable for the whole process. `celery -A celery_app` puts the
# cwd on sys.path only while importing celery_app itself; the
# autodiscover_tasks(["workers"]) import runs later, at worker init, and fails
# with "No module named 'workers'" without this. Placed after the pip layer so
# changing it doesn't invalidate the dependency cache.
ENV PYTHONPATH=/app

EXPOSE 8000

# Overridden by docker-compose for the worker service (celery -A celery_app worker)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
