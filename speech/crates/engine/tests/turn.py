"""The numbers of `src/turn.rs`'s test: DuplexTurn's own runtime over a computed sound.

pip install onnxruntime numpy; git clone https://github.com/rittim/DuplexTurn; python turn.py DuplexTurn <the .onnx file>
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from duplexturn.nano import DuplexTurnNanoONNX  # noqa: E402

t = np.arange(5 * 16_000) / 16_000
voiced = np.where(t < 3.6, np.maximum(np.sin(2 * np.pi * 1.7 * t), 0), 0)
pitch = 2 * np.pi * (130 * t + 6 * np.sin(2 * np.pi * 0.8 * t))
sound = (sum(np.sin(k * pitch) / k for k in range(1, 12)) * 0.1 * voiced).astype(np.float32)
model = DuplexTurnNanoONNX(sys.argv[2])
state = model.create_stream_state()
said = [tick["eou"] for tick in model.step_stream_ticks(state, sound, None, use_duplex=False)]
for seconds in (2, 3, 4, 5):
    print(f"({seconds}, [{', '.join(f'{p:.4f}' for p in said[seconds * 25 - 1])}]),")
