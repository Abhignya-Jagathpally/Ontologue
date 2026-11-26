# Vendored source: gogpt (GO-GPT)

This directory is a verbatim copy (`cp -r`, Python source files only -- no
weights/checkpoints) of the `gogpt/src/gogpt/` package from a local checkout
at `/home/aj0486@students.ad.unt.edu/PFA/cafa6/external/BioReason-Pro-github/gogpt/`
(file mtimes 2026-08-20; that checkout has no `.git` metadata of its own, so no
upstream commit hash is recorded here -- it is a plain directory checkout, not
a git clone), whose upstream project is `github.com/bowang-lab/BioReason-Pro`
(the `gogpt/` subtree). Copied into this repo on 2026-11-22.

This is vendored source, not a pip dependency -- there is no PyPI package
named `gogpt`. `pipeline/baselines_gogpt.py` adds `vendor/gogpt/` to
`sys.path` at runtime and imports `gogpt.inference.GOGPTPredictor` from here.
Model weights (`model.ckpt`, ~3.18GB) are NOT vendored; `GOGPTPredictor.from_pretrained("wanglab/gogpt")`
downloads them from the HuggingFace Hub at runtime.
