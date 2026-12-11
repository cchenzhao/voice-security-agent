"""Join the split v2 checkpoint back into model.safetensors and check its SHA256."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
parts = sorted(HERE.glob("model.safetensors.part*"))
out = HERE / "model.safetensors"
with out.open("wb") as f:
    for p in parts:
        f.write(p.read_bytes())
want = (HERE / "SHA256.txt").read_text().split()[0]
got = hashlib.sha256(out.read_bytes()).hexdigest()
print("ok" if got == want else f"SHA256 mismatch: {got}")
