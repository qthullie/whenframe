# Training on a GPU

The seventeenth round of the protocol ([PROTOCOL.md](PROTOCOL.md)) trains the
small model's image tower on a computer with an NVIDIA GPU. The tuning sets
and the tests are measured where they always were, by the same code; the
GPU computer reads the videos, learns, and exports. These are its steps.

## What the computer needs

- An NVIDIA GPU with its driver: `nvidia-smi` shows it.
- About 150 GB free: every training frame is kept losslessly (WebP), about
  55 KB a frame, 2.5 million frames. The videos themselves are read and
  deleted one at a time.
- Python 3.12 or 3.13, git and ffmpeg.

## The environment

```bash
git clone https://github.com/qthullie/whenframe && cd whenframe
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
# PyTorch's CUDA build for the driver (pytorch.org lists the index for each CUDA version): cu132 for a CUDA 13
# driver, as on the seventeenth round's computer (Windows 11, Python 3.13), where cu128 stops at 2.11
pip install torch==2.15.0 torchvision --index-url https://download.pytorch.org/whl/cu132
pip install open_clip_torch==4.2.2 timm==1.0.31 safetensors==0.8.0 onnx==1.23.2 onnxruntime==1.29.0 \
    openvino==2026.4.1 numpy==2.5.3 transformers pillow jax
pip install --no-deps nncf==3.4.0                   # NNCF pins numpy below 2.5: installed without its pins
pip install "networkx<=3.6.1" "ninja<1.14" psutil "pydot<=4.0.1" rich scikit-learn tabulate
pip install -e .
```

## The steps, in order

1. **The frames** of the training collections and of the two tuning sets
   whenframe's model is checked on while it learns, from the same copies of
   the videos on the Hugging Face Hub, at the instants of the measuring
   computer's caches (`results/instants`), and ActivityNet Captions':

   ```bash
   for d in didemo-all msrvtt charades-train youcook2-train didemo-train charades-tuning activitynet; do
       python scripts/gpu.py frames --dataset $d --out FRAMES --decoders 8
   done
   ```

   A stopped run goes on where it stopped. A video that cannot be read is
   left out and said.

2. **The descriptions** come from the measuring computer, which keeps them
   (`results/cache`: each collection's `*_queries.json`, their embeddings by
   S/16's text tower and S/16's query bank), through the private repository
   qthullie/whenframe-lab, never published:

   ```bash
   git pull                                          # the scripts as the measuring computer last changed them
   git clone https://github.com/qthullie/whenframe-lab lab
   cd lab/descriptions && sha256sum -c SHA256SUMS && cd ../..
   cp lab/descriptions/*.json lab/descriptions/*.npy results/cache/
   ```

3. **The embeddings** of every frame by the original tower (what the leash
   holds each frame near), and by the teacher's two encoders:

   ```bash
   for d in didemo-all msrvtt charades-train youcook2-train didemo-train charades-tuning activitynet; do
       python scripts/gpu.py embed --dataset $d --frames FRAMES --model pe-core-s16-240
   done
   for d in didemo-all msrvtt charades-train youcook2-train activitynet; do
       python scripts/gpu.py embed --dataset $d --frames FRAMES --model siglip2-base
       python scripts/gpu.py embed --dataset $d --frames FRAMES --model pe-core-l14-224
   done
   ```

4. **The tower**, candidates B and C of stage 1:

   ```bash
   python scripts/gpu.py finetune --frames FRAMES --out runs/B
   python scripts/gpu.py finetune --frames FRAMES --out runs/C --activitynet
   ```

   A batch's 256 moments are embedded 32 at a time (`--micro`), the loss's
   gradient carried back to each part, which gives the same gradient as the
   whole batch at once; if the GPU's memory still runs out, `--micro 16` or
   `--checkpointing` changes nothing of what is learnt.

5. **The exports**, at each share of the learnt tower (0.25, 0.5, 0.75, 1),
   as the small model ships them; they go back to the measuring computer
   through qthullie/whenframe-lab (`exports/NAME/`: `onnx/vision_model_int8.xml`
   and `.bin`, and `export.json`):

   ```bash
   python scripts/gpu.py export --tower runs/B --alpha 0.5 --out exports/B-0.5
   ```

What follows, whenframe's model trained on the chosen tower's frames and its
left-out runs, is recorded in [PROTOCOL.md](PROTOCOL.md) before each stage's
numbers.
