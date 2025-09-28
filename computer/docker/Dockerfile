FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get -y upgrade && \
    apt-get -y install \
      xvfb \
      xdotool \
      scrot \
      imagemagick \
      x11vnc \
      dbus-x11 \
      xfce4 \
      xfce4-terminal \
      xfce4-goodies \
      curl \
      git \
      net-tools \
      feh \
      xfonts-base \
      && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy package and install
COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
RUN pip install --upgrade pip && pip install -e .
# Install noVNC
RUN git clone --branch v1.5.0 https://github.com/novnc/noVNC.git /opt/noVNC && \
    git clone --branch v0.12.0 https://github.com/novnc/websockify /opt/noVNC/utils/websockify && \
    ln -s /opt/noVNC/vnc.html /opt/noVNC/index.html

# Copy entrypoint
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/wallpaper.png /app/wallpaper.png
RUN chmod +x /usr/local/bin/entrypoint.sh

# Set XFCE wallpaper
RUN mkdir -p /usr/share/backgrounds/xfce && \
    cp /app/wallpaper.png /usr/share/backgrounds/xfce/xfce-blue.jpg && \
    cp /app/wallpaper.png /usr/share/backgrounds/xfce/xfce-stripes.png && \
    cp /app/wallpaper.png /usr/share/backgrounds/xfce/xfce-teal.jpg && \
    cp /app/wallpaper.png /usr/share/backgrounds/xfce/xfce-verticals.png

# Defaults
ENV DISPLAY_NUM=1
ENV WIDTH=1024
ENV HEIGHT=768
ENV DISPLAY=:$DISPLAY_NUM

EXPOSE 8000 5900 6091

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]


