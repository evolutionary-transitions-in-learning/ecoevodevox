#sudo snap install astral-uv
sudo snap install astral-uv --classic
uv python install 3.13
uv pip install -e .
uv sync
uv pip install wandb matplotlib celluloid jupyter
sudo apt install ffmpeg