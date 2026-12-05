# Use an official Python runtime as a parent image
FROM python:3.11-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.12.12 /uv /usr/local/bin/uv

# Set the working directory in the container
WORKDIR /ReelForge

# Set permissions of the /ReelForge directory to 777
RUN chmod 777 /ReelForge

ENV PYTHONPATH="/ReelForge"
# Inside the container the API must listen on all interfaces for the published port to
# work. docker compose publishes it on 127.0.0.1 of the host only.
ENV REELFORGE_API_HOST="0.0.0.0"

# Install system dependencies from the official Debian mirrors over HTTPS (some
# networks block plain HTTP). Retry a few times, and fail the build immediately if
# every attempt fails, so an image without git/ffmpeg is never produced.
RUN set -u; \
    write_debian_sources() { \
        main_url="$1"; \
        security_url="$2"; \
        rm -f /etc/apt/sources.list.d/debian.sources; \
        printf 'deb %s trixie main\ndeb %s trixie-updates main\ndeb %s trixie-security main\n' \
            "$main_url" "$main_url" "$security_url" > /etc/apt/sources.list; \
        rm -rf /var/lib/apt/lists/*; \
    }; \
    install_system_dependencies() { \
        apt-get update && \
        apt-get upgrade -y && \
        apt-get install -y --no-install-recommends git ffmpeg; \
    }; \
    retry_system_dependencies() { \
        attempt=1; \
        while [ "$attempt" -le 3 ]; do \
            echo "Attempt $attempt: installing system dependencies"; \
            if install_system_dependencies; then \
                return 0; \
            fi; \
            echo "Attempt $attempt failed" >&2; \
            if [ "$attempt" -lt 3 ]; then \
                echo "Retrying in 5 seconds..." >&2; \
                sleep 5; \
            fi; \
            attempt=$((attempt + 1)); \
        done; \
        return 1; \
    }; \
    write_debian_sources \
        "https://deb.debian.org/debian" \
        "https://deb.debian.org/debian-security"; \
    if ! retry_system_dependencies; then \
        echo "Failed to install system dependencies from the Debian mirror" >&2; \
        exit 1; \
    fi; \
    rm -rf /var/lib/apt/lists/*

# Copy dependency inputs first to reuse the Docker dependency layer
COPY requirements.txt requirements-security.txt ./

# Install Python dependencies from the official PyPI index.
RUN export UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=3; \
    uv pip install --system --no-cache --overrides requirements-security.txt \
        -r requirements.txt 'setuptools>=82.0.1' 'wheel>=0.46.2'

# Now copy the rest of the codebase into the image
COPY . .

# Expose the port the app runs on
EXPOSE 8501

# Inside the container the server must listen on 0.0.0.0; the host still restricts
# access to 127.0.0.1 through the Docker port mapping. browser.serverAddress only sets
# the address shown to the browser and cannot replace server.address.
CMD ["streamlit", "run", "./webui/Main.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.serverAddress=127.0.0.1", "--server.enableCORS=True", "--browser.gatherUsageStats=False", "--client.toolbarMode=minimal", "--logger.hideWelcomeMessage=True", "--server.showEmailPrompt=False"]

# 1. Build the Docker image using the following command
# docker build -t reelforge .

# 2. Run the Docker container using the following command
## For Linux or MacOS:
# docker run -v $(pwd)/config.toml:/ReelForge/config.toml -v $(pwd)/storage:/ReelForge/storage -p 127.0.0.1:8501:8501 reelforge
## For Windows:
# docker run -v ${PWD}/config.toml:/ReelForge/config.toml -v ${PWD}/storage:/ReelForge/storage -p 127.0.0.1:8501:8501 reelforge
