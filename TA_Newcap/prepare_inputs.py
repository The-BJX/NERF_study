"""Export the exact resized benchmark inputs, with no fitting."""
from pathlib import Path
from PIL import Image
import numpy as np, json, os
os.chdir(Path(__file__).resolve().parent)
m=json.load(open("meta.json"))
ids=json.load(open("result.json"))["ids"]
root=Path("../NeRF_Benchmark/datasets/processed/newcap")
def stack(key,role):
    return np.stack([np.asarray(Image.open(root/m['frames'][i][key]).resize((128,153),Image.Resampling.LANCZOS)) for i in ids[role]])
np.savez_compressed('inputs.npz',train=stack('mask','train'),gt=stack('file','test'),mask=stack('mask','test'))
