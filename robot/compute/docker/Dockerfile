# The helper (robot/compute/helper.py) for a Linux or Windows computer. The code isn't in the image: start.sh brings the newest at every start, because
# robot and helper need the same. The packages are the ones of the robot's Raspberry Pi, for the same reason.
FROM python:3.13-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends git libegl1 libgles2 libopengl0 libgl1 libgl1-mesa-dri && rm -rf /var/lib/apt/lists/*
RUN useradd -m helper && mkdir /code /key && chown helper /code /key
USER helper
ENV PATH=/home/helper/env/bin:$PATH MUJOCO_GL=egl HOMEBOT_HELPER_KEY=/key/helper.key PYTHONUNBUFFERED=1
ARG REF=main
RUN git clone -q --depth 1 -b $REF https://github.com/tom-f-oconnell/home-robotics /code && python -m venv /home/helper/env \
    && pip install -q --no-cache-dir --only-binary=:all: -r /code/robot/compute/requirements-pi.txt
COPY start.sh /start.sh
VOLUME /key
EXPOSE 7410 7411
ENTRYPOINT ["bash", "/start.sh"]
