# TrueMark - reproducible production image (pinned base + pinned dependencies)
FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
# requirements.lock pins the FULL transitive closure (pip freeze); --no-deps forbids drift, pip check verifies it
COPY requirements.lock ./
RUN pip install --no-deps -r requirements.lock && pip check

COPY src ./src
COPY tests ./tests
COPY data ./data

RUN useradd --create-home truemark && chown -R truemark /app
USER truemark

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=40s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health').status==200 else 1)"
CMD ["python", "-m", "truemark", "run", "--host", "0.0.0.0", "--port", "8000"]
