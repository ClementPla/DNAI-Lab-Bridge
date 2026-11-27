# DNAi lab bridge

Adds DNAi to the **Python functions** panel of Didascalie. By default DNAi runs
on your own computer. If yours has no GPU, it can run on a GPU in the cloud
instead.

```text
Didascalie <-- local socket --> bridge --> DNAi on this computer       (default)
                                       --> HTTPS --> cloud GPU worker  (--cloud)
```

## Running it

You need Python 3.10 or later.

```bash
pip install "dnai-lab-bridge @ git+<this repository's URL>"
python -m dnai_lab_bridge
```

To run DNAi on the cloud GPU instead, ask whoever deployed the worker for its
URL and API key:

```bash
export DNAI_BRIDGE_URL=https://...
export DNAI_BRIDGE_API_KEY=...
python -m dnai_lab_bridge --cloud
```

In cloud mode, frames are sent to Modal's servers. Their file names are not.

Keep the bridge running, and open a project with two labels named **CldU** and
**IdU**. Under **Python functions**, a **DNAi** row appears with these settings:

| Setting | Default | Effect |
| --- | --- | --- |
| Model | Single model | The ensemble of four takes about four times as long. |
| Pixel size | 0.13 µm/px | The resolution of your images. Change the default with `--pixel-size`. |
| CldU colour | Green | The colour of CldU in the Channels panel. The other colour is IdU. |
| Test-time augmentation | On | More robust, but slower. |
| Valid fibers only | On | Keeps bicolor, tricolor and longer patterns. Off also keeps single-color fibers. |
| Remove detected errors | Off | Runs DNAi's error model and removes the fibers it flags. |
| Error threshold | 0.5 | With the setting above: removes fibers at this error probability or higher. |
| Fiber half-width | 3 px | The width of the drawn masks. Changing it does not run DNAi again. |

Frames are downsampled to 0.26 µm/px, the resolution DNAi's models use.

In cloud mode, a frame that takes more than about 5 minutes shows "DNAi is still
running". Click the same row again a little later with the same settings: you
get the result without paying for a second run.

### Saving the fibers as a CSV

**Save output as csv** measures the fibers currently drawn on **CldU** and
**IdU**, including your corrections. Each click writes one CSV to
`~/dnai-fibers` (change this with `--csv-folder`), named after the image. The
masks are not changed. The measurement always runs on your computer.

## Deploying the cloud worker

```bash
pip install -e ".[deploy,dev]"
modal setup
KEY=$(openssl rand -hex 32)
printf 'DNAI_BRIDGE_API_KEY=%s\n' "$KEY" > .env && chmod 600 .env
modal secret create --force dnai-lab-bridge DNAI_BRIDGE_API_KEY="$KEY"
modal deploy -m dnai_lab_bridge.worker
```

The deploy prints the URL. The key is only in `.env`, which git ignores. Set a
spend limit in the Modal workspace before you share access. The worker runs on a
T4, Modal's cheapest GPU. `DNAI_COMMIT` in `dnai_lab_bridge/worker.py` pins the
DNAi version.

## Code

| File | Role |
| --- | --- |
| `bridge.py` | The Didascalie rows, image preparation, masks and CSV; `main()` |
| `dnai.py` | Runs DNAi on one image (used locally and by the worker) |
| `cloud.py` | In `--cloud` mode: submits the image to the worker and polls for the result |
| `worker.py` | The Modal app: a GPU function and a small authenticated HTTP API |

## Tests

```bash
pytest
```

They need neither a GPU nor a Modal account. The CSV tests are skipped when
DNAi is not installed.
