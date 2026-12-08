"""Build the PIN-LEVEL chord matrix (one row per pin pair, chords between pin centres).

Used by the line-strip model (src/strip). Does not touch the endpoint-level
artifacts/chord_matrix.pt. ~32,640 chords, takes about half a minute.
"""
import argparse, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.model_config import ModelConfig
from solver.chord_matrix import build_chord_matrix, save_chord_matrix

p = argparse.ArgumentParser()
p.add_argument("--model-config", type=Path, default=Path("configs/model/config.json"))
p.add_argument("--output", type=Path, default=Path("artifacts/chord_matrix_pins.pt"))
a = p.parse_args()
t = time.time()
data = build_chord_matrix(ModelConfig.from_json(a.model_config), log_every=10000, pin_level=True)
save_chord_matrix(data, a.output)
print(f"{len(data['pairs'])} pin chords, {len(data['val'])} non-zeros, {time.time()-t:.0f}s -> {a.output}")
