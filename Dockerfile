FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml LICENSE ./
COPY src ./src
COPY demo ./demo
RUN pip install --no-cache-dir . && useradd --create-home evalr && mkdir reports && chown evalr:evalr reports
USER evalr
ENTRYPOINT ["evalr"]
CMD ["--help"]
