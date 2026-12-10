# GSB feature-routing gateway — pure Python standard library, no pip deps.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORTS=8080,8000,5000 \
    DIM=2 \
    LAMBDA=1.0 \
    SIGMA=1.0

WORKDIR /app

COPY gateway_core.py gateway_http.py server.py /app/

# Run as a non-root user; all listening ports are unprivileged.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080 8000 5000

HEALTHCHECK --interval=5s --timeout=4s --start-period=2s --retries=20 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3).status==200 else 1)"

CMD ["python", "server.py"]
