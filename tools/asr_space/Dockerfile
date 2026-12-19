FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Modèles téléchargés pendant la construction : le Space répond vite après un réveil
RUN python -c "from huggingface_hub import snapshot_download as d; \
d('facebook/mms-1b-all', allow_patterns=['*.json','model.safetensors','adapter.lin.safetensors','adapter.swh.safetensors','adapter.fra.safetensors']); \
d('abdouaziiz/tshiluba', allow_patterns=['*.json','*.txt','model.safetensors']); \
[d(r) for r in ('khof312/mms-tts-lin','facebook/mms-tts-swh','facebook/mms-tts-fra')]"

COPY --chown=user app.py .
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
