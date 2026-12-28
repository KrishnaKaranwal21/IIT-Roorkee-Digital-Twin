import hashlib
from huggingface_hub import snapshot_download
p = snapshot_download("depth-anything/Depth-Anything-V2-Large-hf", allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
h = hashlib.sha256()
with open(p + "/model.safetensors", "rb") as f:
    while b := f.read(1 << 24): h.update(b)
print(p, "checksum ok" if h.hexdigest() == "4e01e34ed5549b529b70b92d53226bc370f03041977b390d3dde45d47f516cf9" else "CHECKSUM MISMATCH")
