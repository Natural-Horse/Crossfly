# Client host: Docker and NVIDIA Container Toolkit

These commands configure a fresh Ubuntu 20.04 x86_64 host. If Docker GPU access already works, use the verification commands below and continue with the root README. Install a compatible NVIDIA driver before configuring containers; verify it with `nvidia-smi`.

## Docker

```bash
sudo apt-get update
sudo apt-get install -y docker.io curl gnupg ca-certificates
sudo systemctl enable --now docker
sudo groupadd -f docker
sudo usermod -aG docker "$USER"
# Log out and log back in so the group change takes effect.
docker run --rm hello-world
```

Docker's [Ubuntu installation guide](https://docs.docker.com/engine/install/ubuntu/) also provides the current Docker CE repository route.

## NVIDIA GPU runtime

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Verify and obtain Isaac Sim

```bash
nvidia-smi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi
docker pull nvcr.io/nvidia/isaac-sim:5.1.0
```

Follow NVIDIA's [Isaac Sim container guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html) for driver/GPU requirements and registry authentication when needed. CrossFly's `deploy/create_isaac_container.sh` then creates the benchmark container with the required mounts, headless runtime and DDS profile; no interactive Kit settings edits are needed.

The reference deployment reused an already functioning host driver, Docker and ROS Noetic installation. It created a new official-image simulator container and new CrossFly Python environments; it did not reinstall the host OS or restart its Docker daemon.
