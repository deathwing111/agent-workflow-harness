FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY skills ./skills
COPY evals ./evals
ENV PYTHONPATH=/app/src

RUN useradd -m appuser && mkdir -p /app/artifacts && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000

CMD ["uvicorn", "agent_harness.api:app", "--host", "0.0.0.0", "--port", "8000"]
