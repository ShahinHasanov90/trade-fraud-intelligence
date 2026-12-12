# syntax=docker/dockerfile:1
# Multi-stage, non-root, OpenShift-compatible image for the scoring API and
# the MLOps CLI (drift check / retrain CronJobs use the same image).
#
# OpenShift's restricted SCC runs containers with an arbitrary UID that is a
# member of group 0, so everything the app may touch is group-0 owned with
# group permissions equal to user permissions, and nothing depends on a
# passwd entry (HOME=/tmp). Port 8080 (unprivileged).

ARG PYTHON_VERSION=3.11

FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt .
# Runtime deps only: test tooling and the optional SHAP explainer stay out.
RUN grep -vE '^(pytest|shap)' requirements.txt > requirements.runtime.txt \
    && pip install -r requirements.runtime.txt
COPY setup.py pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

FROM python:${PYTHON_VERSION}-slim AS runtime
# No apt packages needed: the manylinux wheels of xgboost and scikit-learn
# vendor their own libgomp (xgboost.libs/, scikit_learn.libs/).
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp \
    OMP_WAIT_POLICY=PASSIVE \
    FRAUD_DETECTOR_CONFIG=/app/config/model_config.yaml
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY config ./config
RUN chgrp -R 0 /app && chmod -R g=u /app
USER 1001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=30s \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).status == 200 else 1)"
CMD ["uvicorn", "fraud_detector.api.app:app", "--host", "0.0.0.0", "--port", "8080"]
