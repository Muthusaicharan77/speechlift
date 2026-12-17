# Headless CPU runtime of the streaming CLI:
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/audio" speechlift:spec \
#     --model /audio/model.onnx --input /audio/in.wav --output /audio/out.wav --gain-db 6
FROM python:3.13.5-slim-bookworm@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# Only what stream.py imports, at the versions of the Pi lock.
COPY requirements/pi.lock requirements/pi.lock
RUN pip install --no-cache-dir --only-binary=:all: --constraint requirements/pi.lock numpy onnxruntime soundfile

COPY speechlift/__init__.py speechlift/dsp.py speechlift/stream.py speechlift/

# The untrained fixture graph, for smoke tests; the build fails if it is not the recorded file.
COPY tests/fixtures/causal12-fp32.onnx tests/fixtures/causal12-fp32.json tests/fixtures/
RUN python -c "import hashlib, json; \
entry = json.load(open('tests/fixtures/causal12-fp32.json')); \
got = hashlib.sha256(open('tests/fixtures/' + entry['file'], 'rb').read()).hexdigest(); \
assert got == entry['sha256'], f'fixture SHA256 {got}, recorded ' + entry['sha256']"

ENTRYPOINT ["python", "-m", "speechlift.stream"]
