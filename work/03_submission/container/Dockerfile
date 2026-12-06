FROM python:3.14-slim

WORKDIR /app/program/solution
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chmod +x run.sh
ENV DATA_ROOT=/input OUTPUT_DIR=/output PYTHONUTF8=1
ENTRYPOINT ["/app/program/solution/run.sh"]
CMD ["--task", "all"]
