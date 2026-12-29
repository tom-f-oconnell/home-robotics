# LeHome on the 3090: ready-made folding benchmark

Goal: while the 3090 is available, run the LeHome challenge's own folding task (two SO-101
arms, Isaac Sim 5.1 / Isaac Lab, PhysX particle cloth) and record **peak GPU memory with
and without camera rendering**. Nobody publishes these numbers, and they decide whether the
3060 (12 GB) or 2070 (8 GB) can run it. Nothing here has been run yet: I have no GPU.

## What uses the GPU here

LeHome steps its cloth on the **CPU** (`--device cpu`; the README says GPU physics has
"garment physics issues"). So the GPU is mostly doing Isaac Sim's RTX rendering for the
three 640x480 cameras the policy sees, plus Isaac Sim's own baseline. That's why the
no-camera run matters: it tells us how much memory rendering costs. Cameras are needed to
train/evaluate image-based policies (ACT, SmolVLA), not to simulate the cloth.

## 1. Install (~40 GB disk)

**Ubuntu 26.04:** not on NVIDIA's supported list for Isaac Sim 5.1 (only 22.04 and 24.04
are), but I found nothing that blocks it. Checked:
- The Isaac Sim 5.1 wheels LeHome pins are tagged `manylinux_2_35` (needs glibc 2.35 or
  newer, so a newer Ubuntu is fine) and `cp311`. `uv` downloads its own Python 3.11, so
  the system Python version doesn't matter.
- Driver: NVIDIA lists **580.65.06** as the tested driver for 5.1. Use a 580-series
  *production branch* driver (`sudo ubuntu-drivers list`, then e.g.
  `sudo apt install nvidia-driver-580`). On a forum thread NVIDIA staff blamed a 595
  "new feature branch" driver for 5.1 not working, so avoid that one if 26.04 offers it.
  `nvidia-smi` shows the version.
- **Driver 595 (Tom's 3090 machine has 595.112.07):** NVIDIA staff
  [call 595.x a known problem with Isaac Sim 5.1](https://forums.developer.nvidia.com/t/isaac-sim-5-1-0-crashes-on-startup-with-rtx-4090-on-ubuntu-24-04-4-segfaulting-in-librtx-scenedb-plugin-so-after-iommu-was-disabled/371957)
  and not validated for it. Reports with 595.71 on an RTX 4090 crash at renderer startup
  with a segfault in `librtx.scenedb.plugin.so`, even with `--headless`. Disabling IOMMU,
  clearing caches and `--/rtx/verifyDriverVersion/enabled=false` didn't help. I found no
  report for 595.112 or a 3090, so try it as it is. If it crashes like that, I found no fix
  that leaves the system driver alone. Docker doesn't help, because the container uses the
  host's driver. The options are a 580 driver once nobody else's job is using the GPU, or
  another machine.
- The apt line below may need a package renamed on 26.04; if `apt` says a package
  doesn't exist, try `apt search` for it (e.g. `libglu1-mesa`) and install the match.

Not tested on 26.04 by anyone I could find. If the native install fails, the fallback is
LeHome's Docker image (step 1b): it carries its own Ubuntu userland and Python, but it
still uses the host's NVIDIA driver, so the driver advice above applies to it too.

```bash
# system libraries (only needed on a headless/server install)
sudo apt install -y libglu1-mesa libgl1 libegl1 libxrandr2 libxinerama1 libxcursor1 libxi6 libxext6 libx11-6
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/lehome-official/lehome-challenge.git
cd lehome-challenge
uv sync                                   # Python 3.11 venv with Isaac Sim 5.1 + LeRobot
cd third_party && git clone https://github.com/lehome-official/IsaacLab.git && cd ..
source .venv/bin/activate
# IsaacLab pins flatdict==4.0.1, whose build needs pkg_resources, which setuptools 81+
# dropped. isaaclab.sh hides a failed install, so pin an older setuptools for builds.
echo 'setuptools<81' > /tmp/build-constraints.txt
export UV_BUILD_CONSTRAINT=/tmp/build-constraints.txt
./third_party/IsaacLab/isaaclab.sh -i none
uv pip install -e ./source/lehome

# check: this must print a path, not None
python -c "import importlib.util as u; print(u.find_spec('isaaclab'))"

# assets (scenes, garments, robots) and example demonstrations
hf download lehome/asset_challenge --repo-type dataset --local-dir Assets
hf download lehome/dataset_challenge_merged --repo-type dataset --local-dir Datasets/example

# this repo, for the benchmark script in step 3
git clone https://github.com/tom-f-oconnell/home-robotics.git ~/home-robotics
```

If the check prints `None`, install IsaacLab's core package directly, which shows the
real error if there is one (keep `UV_BUILD_CONSTRAINT` set):

```bash
uv pip install -e third_party/IsaacLab/source/isaaclab -e third_party/IsaacLab/source/isaaclab_assets \
    -e third_party/IsaacLab/source/isaaclab_tasks
```

The first Isaac Sim launch compiles shaders and can take 5 to 15 minutes. That's normal.
On first launch Isaac Sim also asks you to accept NVIDIA's licence
([Isaac Sim licence](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses-isaac-sim.html)).
Accepting it is your decision. Before step 3, start Isaac Sim once by hand (step 2 does
that, or run `python -c "import isaacsim"` in the venv), read the licence and answer the
prompt. Step 3's unattended runs would otherwise stop at the question.

### 1b. Docker fallback (if the native install fails)

```bash
# NVIDIA Container Toolkit, so containers can see the GPU
# (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
sudo apt install -y docker.io nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
wget https://huggingface.co/datasets/lehome/docker/resolve/main/lehome-challenge.tar.gz
docker load -i lehome-challenge.tar.gz
git clone https://github.com/tom-f-oconnell/home-robotics.git ~/home-robotics
# --gpus all is missing from LeHome's own docs but is needed for the GPU.
# -e ACCEPT_EULA=Y accepts NVIDIA's Isaac Sim licence on your behalf; read it first:
# https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses-isaac-sim.html
docker run -it --gpus all -e ACCEPT_EULA=Y -v ~/home-robotics:/home-robotics lehome-challenge
# inside: cd /opt/lehome-challenge && source .venv/bin/activate
#         then download assets/datasets as in step 1 and run step 3 with
#         bash /home-robotics/sim/laundry_folding/lehome/benchmark.sh
```

If `nvidia-container-toolkit` isn't in 26.04's archive, add NVIDIA's apt repository as
the linked guide says. Inside the container, `nvidia-smi` must work for the
memory logger; if it doesn't, run `tools/gpu_mem_run.sh`'s sampling on the host instead.

## 2. See it work (optional)

```bash
python -m scripts.dataset_sim replay --dataset_root Datasets/example/top_long_merged \
    --num_replays 1 --start_episode 0 --end_episode 1 --disable_depth --device cpu --enable_cameras
```

This replays a recorded human demonstration of folding a long-sleeve top.

### Over SSH (no window)

Run the same replay headless and have it record the cameras to video:

```bash
python -m scripts.dataset_sim replay --dataset_root Datasets/example/top_long_merged \
    --num_replays 1 --start_episode 0 --end_episode 1 --disable_depth --device cpu --enable_cameras \
    --headless --output_root outputs/replay
find outputs/replay -name "*.mp4"
```

Then copy the videos to your own machine, for example
`scp -r <host>:<path-to-lehome-challenge>/outputs/replay/top_long_merged/videos .`

- `--output_root` must not be `Datasets/example`. The replay writes a new dataset to
  `<output_root>/<dataset folder name>` and deletes that folder first if it exists, so
  pointing it at the source would delete the demonstration.
- `--enable_cameras` is needed for videos. Without it nothing is rendered.
- The episode is saved whether or not the replay reaches the folded state, unless you add
  `--save_successful_only`.

For a live view, use `--livestream 2` instead of `--headless`, and connect with NVIDIA's
Isaac Sim WebRTC Streaming Client. It needs UDP port 47998 and TCP port 49100 open
between the two machines, so an SSH tunnel alone isn't enough. Use the same network or a
VPN. X forwarding would work, but it's very slow for a 3D renderer.

These steps are taken from LeHome's source (`scripts/utils/dataset_replay.py`) and NVIDIA's
docs. They haven't been run.

## 3. Benchmark GPU memory (headless, ~10 to 20 minutes)

This doesn't need step 2. It runs its own replays.

It's fine if someone else's job is using the GPU. Leave it alone: the results report the
run's own share as `peak_minus_baseline_mib`, and `own_peak_mib` is the highest total of
the processes that started after the benchmark did. `others_min_mib` and `others_max_mib`
show whether the other jobs' memory changed during the run. If those two are far apart,
use `own_peak_mib`. The per-process samples are in `gpu_mem_<label>_procs.csv`.

From the `lehome-challenge` folder, with the venv active:

```bash
bash ~/home-robotics/sim/laundry_folding/lehome/benchmark.sh Datasets/example/top_long_merged
```

It replays one demonstration three times:

| Label | What |
| --- | --- |
| `replay_nocam` | cloth + robot only, no camera rendering |
| `replay_cam` | challenge default, three 640x480 RGB cameras |
| `replay_cam_lowmem` | cameras plus memory savers: `--rendering_mode performance`, texture streaming budget 25% (default 60%), DLSS performance mode |

and writes `gpu_mem_results.csv` (peak MiB, baseline MiB in use before starting, seconds).
Please send that file back. Close other GPU programs first, or at least note what's open,
because the desktop's own memory is counted.

If the `--kit_args` line errors, remove it and rerun just that case: Isaac Lab's flag
names have moved between versions. Setting names are from NVIDIA's
[performance handbook](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/reference_material/sim_performance_optimization_handbook.html)
(written for 6.3, LeHome is on 5.1).

## 4. If there's time: the same on the 3060

Same command with `GPU=1` (or whichever index `nvidia-smi` shows for the 3060):

```bash
GPU=1 CUDA_VISIBLE_DEVICES=1 bash ~/home-robotics/sim/laundry_folding/lehome/benchmark.sh
```

## Next (not done yet)

Putting AhaRobot into LeHome means a USD conversion of `robot/aharobot/aharobot.urdf`
(Isaac Lab's `convert_urdf.py`), a new articulation config and new observation/action
spaces in `source/lehome/lehome/tasks/bedroom/`. Worth doing only after these numbers say
which card it can run on.
