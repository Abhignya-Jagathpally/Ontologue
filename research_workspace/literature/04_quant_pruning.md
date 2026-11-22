# Quantization & Pruning for GO-Term Prediction — Literature Note

## 1. Post-training quantization (PTQ) vs. quantization-aware training (QAT)

Both techniques map high-precision (fp32/fp16/bf16) weights and/or activations to
lower-bit representations (int8, int4, nf4) to shrink memory footprint and
accelerate matmuls. (Parthasarathy et al., 2024) treats quantization as one of
the seven standard fine-tuning-adjacent stages and frames PTQ and QAT as a
latency/accuracy trade-off axis, which is the framing adopted here.

**PTQ** quantizes an already-trained model without further gradient updates,
using a small calibration set to pick scale/zero-point parameters (or, for
aggressive schemes, to solve a layer-wise reconstruction problem).
(Dettmers et al., 2022) — LLM.int8() — showed 8-bit matmul with per-channel
outlier handling matches fp16 accuracy with no retraining. (Frantar et al.,
2023) — GPTQ — reaches 3–4 bit weights via one-shot layer-wise Hessian-based
reconstruction; (Lin et al., 2024) — AWQ — improves on this by protecting a
small fraction of "salient" weight channels identified from activation
magnitude, avoiding GPTQ's calibration-set overfitting. PTQ's appeal is cost:
minutes to hours, no backprop, no retraining compute.

**QAT** inserts fake-quantization ops during training so the model learns
weights robust to rounding error — the classical formulation is (Jacob et
al., 2018); the LLM-era version, (Liu et al., 2023) LLM-QAT, uses data-free
distillation from the full-precision model to train a low-bit student,
recovering more accuracy than PTQ at ≤4-bit but at the cost of a full extra
training pass. QAT is strictly more expensive and only justified when PTQ's
accuracy loss is unacceptable.

## 2. Structured vs. unstructured pruning

**Unstructured pruning** removes individual weights by a saliency criterion
(magnitude, Hessian-based, activation-based), producing sparse but
irregularly-shaped matrices. (Han et al., 2015) established magnitude
pruning plus retraining for CNNs; for LLMs, (Frantar & Alistarh, 2023)
SparseGPT and (Sun et al., 2023) Wanda both reach 50%+ sparsity on one GPU
in minutes via one-shot reconstruction or a weight×activation-norm
heuristic, without retraining. Caveat: fine-grained sparsity needs
specialized sparse-matmul kernels for real speedups — on dense tensor cores
it mainly saves storage, not FLOPs.

**Structured pruning** removes whole units — attention heads, MLP channels,
entire layers — leaving a smaller dense network that runs on ordinary dense
kernels with no special support needed. (Ma et al., 2023) LLM-Pruner and
SliceGPT-style layer removal are the representative methods; both typically
need short recovery fine-tuning afterward. Structured pruning gives real
speedup/memory wins on any hardware but is coarser and usually lossier per
unit of compression than unstructured.

## 3. Is this actually worth prioritizing for Phase I?

No — not as an accuracy or latency lever. The actual bottleneck here is disk
(most storage lives on the 4TB mount, home is tight) and GPU courtesy (2×
H100 96GB shared with other users' jobs), not inference latency or edge
deployment. An ESM2-650M or even 3B encoder plus a small text decoder fits
comfortably in 96GB fp16/bf16 with room to spare — no VRAM pressure to
relieve. The GUARDRAILS capacity-ladder finding (8M→3B barely moves the
MP-vs-PK ranking, Ontologue-PK) suggests compression is similarly unlikely
to change which architecture wins — it is not a lever for this project's
main scientific question.

There are, however, two concrete near-term reasons to still touch this now,
both operational rather than scientific:
- **Disk**: PTQ (int8/int4) checkpoints of ESM2-3B are 2–4x smaller than
  bf16, directly easing the home-disk constraint when caching multiple
  capacity-ladder checkpoints.
- **Courtesy / sweep throughput**: fast PTQ (AWQ/GPTQ-style, applied
  post-hoc to a frozen ESM2 encoder used only for embedding extraction) cuts
  per-model memory and compute during the capacity-ladder embedding pass,
  letting it share the GPUs more politely and run more ladder points per
  GPU-hour.

Everything else — QAT, structured/unstructured pruning for latency — is a
Phase II (deployment/serving) concern, not a Phase I concern.

## 4. Recommendation for `pipeline/quantization.py` / `pipeline/pruning.py`

- **Implement now**: a thin `quantization.py` wrapping PTQ only — int8
  (bitsandbytes/LLM.int8()-style) for the frozen ESM2 encoder used in
  embedding extraction, behind a config flag, so capacity-ladder runs can
  optionally quantize the 3B backbone to save disk/VRAM headroom. Validate
  per GUARDRAILS discipline: benchmark quantized vs. full-precision
  embeddings against frozen mean-pool + TRIV-3 before trusting any
  speed/disk win doesn't quietly cost Fmax.
- **Defer**: QAT (needs a full retrain pass — not worth it until a
  latency-bound Phase II serving target exists) and GPTQ/AWQ's heavier
  calibration machinery (marginal gain over int8 on a frozen encoder).
- **`pruning.py`**: defer entirely for Phase I. Write only a stub defining
  the interface (structured head/layer pruning vs. unstructured magnitude
  pruning) with a comment pointing to SparseGPT/Wanda/LLM-Pruner for Phase
  II website-serving. No pruning experiments now — there is no capacity
  bottleneck motivating it, and it would burn compute without being a
  credible lever on the ranking question this project is testing.

## 5. Open questions / risks

- Does int8 PTQ on ESM2 change per-residue embedding geometry enough to shift
  GO-term predictions in a way that looks like signal but is actually a
  quantization artifact (analogous to the GUARDRAILS "N-terminal attention
  sink" false positive)? Must gate on the mean-pool/TRIV-3 baseline, not just
  check overall Fmax.
- AWQ/GPTQ calibration sets are built for decoder-only causal LMs; their
  layer-wise reconstruction assumptions may not transfer cleanly to ESM2's
  bidirectional encoder — needs a small pilot before trusting reported
  bit-width/accuracy curves.
- If Phase II website serving becomes real, structured pruning + int8 PTQ
  should be revisited together (compounding compression), but that decision
  should wait for an actual latency/cost budget from the deployment target.

## References

- Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8():
  8-bit Matrix Multiplication for Transformers at Scale. *arXiv:2208.07339*.
- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ:
  Accurate Post-Training Quantization for Generative Pre-trained
  Transformers. *arXiv:2210.17323*.
- Frantar, E., & Alistarh, D. (2023). SparseGPT: Massive Language Models Can
  Be Accurately Pruned in One-Shot. *arXiv:2301.00774*.
- Han, S., Pool, J., Tran, J., & Dally, W. (2015). Learning both Weights and
  Connections for Efficient Neural Networks. *arXiv:1506.02626*.
- Jacob, B., Kligys, S., Chen, B., et al. (2018). Quantization and Training
  of Neural Networks for Efficient Integer-Arithmetic-Only Inference.
  *CVPR 2018 / arXiv:1712.05877*.
- Lin, J., Tang, J., Tang, H., et al. (2024). AWQ: Activation-aware Weight
  Quantization for LLM Compression and Acceleration. *arXiv:2306.00978*.
- Liu, Z., Oguz, B., Zhao, C., et al. (2023). LLM-QAT: Data-Free Quantization
  Aware Training for Large Language Models. *arXiv:2305.17888*.
- Ma, X., Fang, G., & Wang, X. (2023). LLM-Pruner: On the Structural Pruning
  of Large Language Models. *arXiv:2305.11627*.
- Parthasarathy, V. B., Zafar, A., Khan, A., & Shahid, A. (2024). The
  Ultimate Guide to Fine-Tuning LLMs from Basics to Breakthroughs.
  *arXiv:2408.13296*.
- Sun, M., Liu, Z., Bair, A., & Kolter, J. Z. (2023). A Simple and Effective
  Pruning Approach for Large Language Models (Wanda). *arXiv:2306.11695*.
