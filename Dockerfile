FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py evaluation.json ./
COPY dataset dataset
COPY web web
COPY .streamlit .streamlit
USER 10001
ENV HOME=/tmp
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s CMD python -c "import os,urllib.request; urllib.request.urlopen('http://localhost:'+os.getenv('PORT','8000')+'/health')"
CMD ["sh","-c","exec gunicorn --bind 0.0.0.0:${PORT:-8000} --threads 4 --timeout 90 api:app"]
