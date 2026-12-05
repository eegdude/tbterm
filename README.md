# tbterm

Watch a training run from your SSH terminal. **tbterm** reads TensorBoard event files directly on the server and plots loss, accuracy, and other scalars as they arrive. Open a GPU memory pane beside them to see how much memory each device is using.

![Training loss and validation accuracy on the left, live GPU memory for four devices on the right](docs/training-dashboard.png)

*A sample run at step 1,200 alongside three minutes of GPU readings. The terminal captures use simulated data.*

## Run it over SSH

On the training server, install [tbterm from PyPI](https://pypi.org/project/tbterm/) using Python 3.10 or later. Replace `/path/to/runs` with a run directory or the parent of several runs.

```sh
python -m pip install tbterm
tbterm --logdir /path/to/runs
```

To install from source, clone the repository and install from the checkout.

```sh
git clone https://github.com/eegdude/tbterm.git
cd tbterm
python -m pip install .
```

If you already have the wheel, install it with `python -m pip install ./tbterm-0.5.0-py3-none-any.whl`.

Once installed, you can launch it directly from your laptop. If you installed into a virtual environment, use the full path to its `bin/tbterm` in the SSH command.

```sh
ssh -t user@server 'tbterm --logdir /path/to/runs'
```

tbterm checks for new data every 3 seconds. Set `--refresh 10` for a 10-second interval, or press `r` for an immediate update. Use a UTF-8 terminal with a font that includes Braille characters for the plotted lines.

## Arrange your panes

A new dashboard opens with up to four scalar charts. Press `1` to choose a run for the whole dashboard. Click a pane and press `2` to choose its metric. **+ Add graph** adds a tab to the active pane’s stack. **×** removes the graph from the layout and keeps its event data on disk.

![Dragging loss onto accuracy to make tabs, switching tabs, then splitting the two charts into rows and back into columns](docs/docking.gif)

| To do this | With the mouse | With the keyboard |
| --- | --- | --- |
| Split the view | Drag a pane’s colored grip to the left, right, top, or bottom edge of another pane | Press `m`, choose the destination pane, then choose a side |
| Stack graphs as tabs | Drop the grip in the center of another pane | Press `m`, choose the destination, then **Stack as tabs** |
| Switch graphs | Click a tab | `[` and `]` switch tabs in a stack. `p` cycles through all panes |
| Resize a split | Drag the divider and release to redraw | Shift + arrow keys |
| Zoom or restore | Double-click the plot or click **Zoom** / **Back** | `z` |
| Add or close a graph | Click **+ Add graph** or **×** | `+` or `-` |

For three plots in one column, drop the second below the first, then the third below the second. [See a dashboard with three rows beside a tab stack.](docs/dashboard.png)

## Monitor GPU memory

Press **`g`** to open the GPU source picker. Each device gets a consistent color, and the legend shows its ID and latest reading. Click the pane title or press `2` to switch sources.

| Source | When to use it | What you see |
| --- | --- | --- |
| **Live** | Check the NVIDIA GPUs on the host running tbterm. This also works with an empty log directory. | Device-wide memory used, sampled with `nvidia-smi`, in GiB against elapsed seconds. Sampling stops when you close the last live pane. |
| **Logs** | Review GPU memory that your training job wrote to TensorBoard. | Per-GPU readings on a shared training-step axis, in the unit used by the logged metric. |

![Four colored GPU memory traces from TensorBoard logs, with readings in GiB above the chart and training steps below](docs/gpu-memory.png)

To get this four-device view with your own logs, write one scalar tag per GPU, such as `gpu/0/memory_used_gib` and `gpu/1/memory_used_gib`. If each GPU writes a separate run, use the same tag (for example, `gpu/memory_used_gib`) in sibling runs named `GPU 0`, `GPU 1`, and so on.

## Pick up where you left off

Launch tbterm with the same log directory under the same server account. It automatically restores your run, pane metrics, GPU sources, split sizes, tab order, active tabs, and zoom. Logged curves reload from the event files. A live GPU pane starts a fresh history when you reconnect.

On Linux, dashboard settings are saved under `$XDG_STATE_HOME/tbterm/layouts/`, which defaults to `~/.local/state/tbterm/layouts/`. The viewer reads nested runs, supports both scalar summaries and scalar tensors, and keeps the latest 4,096 distinct steps per metric.

Press `?` for the controls or `q` to quit.
