"""Event camera data utilities for HDF5 event datasets.

Converts raw DVS events (x, y, p, t) stored in HDF5 files into
2-channel (ON/OFF polarity) event histogram frames compatible
with the SNN detection pipeline.

Expected HDF5 structures (any of):
  /events/x, /events/y, /events/p, /events/t   (grouped under 'events')
  /x, /y, /p, /t                                (flat, top-level datasets)

Optional HDF5 attributes for sensor dimensions:
  height, width  (or sensor_height, sensor_width)
  If not present, dimensions are inferred from event coordinates.

Dataset directory layout:
  datasets/spark/train/
    events/           # HDF5 event files (one per frame/time-window)
      frame_0001.h5
      frame_0002.h5
    labels/           # YOLO-format labels (parallel to events/)
      frame_0001.txt
      frame_0002.txt

Save convention:
  Each .h5 file contains events for one time window (frame).
  The user bins their v2e / DVS output into per-frame files during
  dataset preparation.
"""

import numpy as np


def load_event_frame(path):
    """Load events from HDF5 and build a 3-channel event histogram frame.

    Channel 0: ON event counts  (positive polarity, p > 0)
    Channel 1: OFF event counts (negative/zero polarity)
    Channel 2: zeros (padding for cv2 pipeline compatibility)

    The third channel is discarded at the dataloader output boundary,
    producing a 2-channel (ON, OFF) tensor for the SNN model.

    Args:
        path: Path to HDF5 (.h5 / .hdf5) file containing events.

    Returns:
        frame: (H, W, 3) uint8 numpy array.
    """
    import h5py

    with h5py.File(path, 'r') as f:
        # --- Read sensor dimensions from attributes (if available) ---
        height = None
        width = None
        for h_key in ('height', 'sensor_height', 'H'):
            if h_key in f.attrs:
                height = int(f.attrs[h_key])
                break
        for w_key in ('width', 'sensor_width', 'W'):
            if w_key in f.attrs:
                width = int(f.attrs[w_key])
                break

        # --- Read events from grouped or flat structure ---
        g = f['events'] if 'events' in f else f
        x = np.asarray(g['x'], dtype=np.int64)
        y = np.asarray(g['y'], dtype=np.int64)
        p = np.asarray(g['p'], dtype=np.int64)

    # --- Infer dimensions from events if not in metadata ---
    if height is None:
        height = int(y.max()) + 1 if len(y) > 0 else 640
    if width is None:
        width = int(x.max()) + 1 if len(x) > 0 else 640

    # --- Clamp coordinates to valid range ---
    np.clip(x, 0, width - 1, out=x)
    np.clip(y, 0, height - 1, out=y)

    # --- Separate polarities (supports {0,1} and {-1,1} conventions) ---
    on_mask = p > 0
    off_mask = ~on_mask

    # --- Fast histogram via bincount ---
    n_pixels = height * width
    on_idx = y[on_mask] * width + x[on_mask]
    off_idx = y[off_mask] * width + x[off_mask]

    on_hist = np.bincount(on_idx, minlength=n_pixels).reshape(height, width)
    off_hist = np.bincount(off_idx, minlength=n_pixels).reshape(height, width)

    # --- Pack into 3-channel frame: [ON, OFF, zeros] ---
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = np.clip(on_hist, 0, 255).astype(np.uint8)
    frame[:, :, 1] = np.clip(off_hist, 0, 255).astype(np.uint8)

    return frame


def get_event_frame_shape(path):
    """Get the (height, width) of an event frame without building the full histogram.

    Used by verify_image_label to validate HDF5 files without heavy computation.

    Args:
        path: Path to HDF5 (.h5 / .hdf5) file.

    Returns:
        (height, width) tuple.
    """
    import h5py

    with h5py.File(path, 'r') as f:
        for h_key in ('height', 'sensor_height', 'H'):
            if h_key in f.attrs:
                height = int(f.attrs[h_key])
                break
        else:
            g = f['events'] if 'events' in f else f
            y = np.asarray(g['y'], dtype=np.int64)
            height = int(y.max()) + 1 if len(y) > 0 else 640

        for w_key in ('width', 'sensor_width', 'W'):
            if w_key in f.attrs:
                width = int(f.attrs[w_key])
                break
        else:
            g = f['events'] if 'events' in f else f
            x = np.asarray(g['x'], dtype=np.int64)
            width = int(x.max()) + 1 if len(x) > 0 else 640

    return height, width
