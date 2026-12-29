# Physical fused PTX replay

Build remotely using the standalone Cargo manifest, then run the executable
on a compatible NVIDIA device. It must load all 52 shipped entry points,
execute all six fused entries and compare them with independent bounded host
references. Simple arithmetic and permutation compare exact f32 bits;
GELU and softmax use stated numerical tolerances. No absence-of-device skip.
This is a bounded replay, not a proof of every input or a CUDA race proof.
