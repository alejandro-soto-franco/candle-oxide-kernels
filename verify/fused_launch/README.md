# Fused launch width witness

Compares checked host launch plans to independently widened integer bounds,
then replays admitted stride and final column additions with Tarskian's
checked u64 program and Ferrum's byte-extent guard. The 32-bit PTX loop
uses the first post-body column in its exit comparison. Values that fit
u32 initially can still wrap there, so width plus rounded stride is
bounded by 2^32. This is a finite integer witness, not a memory or CUDA
execution proof.

Run `cargo run --locked --release --manifest-path verify/fused_launch/Cargo.toml`.
