FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py benchmark_ui.py night.css ranks.js network.js network.css controls.css comparison_view.py ml1_view.py network.py ./
COPY results/ml1-final ./results/ml1-final
COPY results/comparison ./results/comparison
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY assets ./assets
RUN mkdir -p /app/data && chown 10001:10001 /app/data
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001:10001
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]
