# San3a Backend + Python AI Microservice (Hugging Face Spaces / Docker, port 7860)
FROM node:22-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Install Python AI dependencies
COPY ai_service/requirements.txt /app/ai_service/requirements.txt
RUN python3 -m venv /app/ai_venv \
    && /app/ai_venv/bin/pip install --no-cache-dir -r /app/ai_service/requirements.txt

# 2. Install & build Node.js Backend dependencies
COPY backend/package*.json /app/backend/
WORKDIR /app/backend
RUN npm install

# 3. Copy runtime code & AI model artifacts
WORKDIR /app
COPY database /app/database
COPY ai_service /app/ai_service
COPY pricing.py recommender.py job_catalog.csv /app/
COPY models /app/models
COPY backend /app/backend

RUN cd /app/backend && npm run build \
    && mkdir -p /app/backend/storage \
    && chmod -R 777 /app/backend/storage

ENV NODE_ENV=production
ENV PORT=7860
ENV AUTO_MIGRATE_DB=true
ENV USE_IN_MEMORY_REDIS=true
ENV CORS_ORIGIN=*
ENV AI_SERVICE_URL=http://127.0.0.1:8001
ENV AI_INTERNAL_API_KEY=san3a_prod_internal_ai_key
ENV SMTP_HOST=smtp.gmail.com
ENV SMTP_PORT=465
ENV AUTO_VERIFY_ON_REGISTER=true

EXPOSE 7860

CMD ["/bin/sh", "-c", "/app/ai_venv/bin/uvicorn ai_service.main:app --host 127.0.0.1 --port 8001 & exec node /app/backend/dist/server.js"]
