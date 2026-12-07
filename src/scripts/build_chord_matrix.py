import argparse, sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.model_config import ModelConfig
from solver.chord_matrix import build_chord_matrix, save_chord_matrix

p = argparse.ArgumentParser()
p.add_argument("--model-config", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
t = time.time()
data = build_chord_matrix(ModelConfig.from_json(a.model_config))
save_chord_matrix(data, a.output)
print(f"{len(data['pairs'])} chords, {len(data['val'])} non-zeros, {time.time()-t:.0f}s -> {a.output}")
