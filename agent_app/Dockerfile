FROM python:3.11-slim
WORKDIR /workspace
COPY app/requirements.txt app/requirements-sasrec.txt app/
COPY agent_app/requirements.txt agent_app/requirements.txt
RUN pip install --no-cache-dir -r agent_app/requirements.txt
COPY src/ src/
COPY agent_app/Studio.py agent_app/Studio.py
COPY scripts/run_agent_studio.sh scripts/run_agent_studio.sh
ENV AGENT_STUDIO_ADDRESS=0.0.0.0
EXPOSE 8502
CMD ["bash", "scripts/run_agent_studio.sh"]
