# Scrapybara OSS - Computer

Minimal xdotool-backed Computer Use API exposing a simple FastAPI server for mouse/keyboard actions and screenshots.

## Quickstart

```bash
docker build -t scrapybara-computer -f docker/Dockerfile .
docker run --rm \
  -e WIDTH=1024 -e HEIGHT=768 -e DISPLAY_NUM=1 \
  -p 8000:8000 -p 5900:5900 -p 6091:6091 \
  scrapybara-computer
```

Stream is available at http://localhost:6091
