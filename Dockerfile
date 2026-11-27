FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_PATH=/srv/models/ndr_classifier_v2.joblib
COPY requirements.lock pyproject.toml ./
COPY ndr_ml/ ./ndr_ml/
RUN pip install --no-cache-dir -r requirements.lock && pip install --no-cache-dir --no-deps . \
    && useradd --create-home --uid 10001 ndr && mkdir /srv/models && chown ndr:ndr /srv/models
USER ndr
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)" || exit 1
CMD ["uvicorn", "ndr_ml.api:app", "--host", "0.0.0.0", "--port", "8000"]
