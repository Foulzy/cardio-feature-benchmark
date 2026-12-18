FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py benchmark_ui.py night.css ranks.js ./
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY assets ./assets
COPY data ./data
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]
