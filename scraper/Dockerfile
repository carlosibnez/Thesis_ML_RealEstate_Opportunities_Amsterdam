FROM python:3.11-slim

WORKDIR /app

# Install required system dependencies + Chromium for Selenium
RUN apt-get update && apt-get install -y \
    gcc \
    chromium \
    chromium-driver \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY scraper/requirements.txt /app/requirements.txt

# Install Python requirements
RUN pip install --no-cache-dir -r requirements.txt

# Copy scraper code
COPY scraper/ /app/

# Environment variables for Selenium
ENV CHROME_BIN=/usr/bin/chromium
ENV CHROMEDRIVER_PATH=/usr/bin/chromedriver

# Default command: run scraper in a loop
CMD ["python", "scraper.py"]
