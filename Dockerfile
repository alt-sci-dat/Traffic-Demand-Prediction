FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY configs ./configs
# Mount dataset/ and artifacts/ at runtime: docker run -v $PWD/dataset:/app/dataset -v $PWD/artifacts:/app/artifacts
ENTRYPOINT ["traffic-demand"]
CMD ["train", "--run-name", "docker"]
