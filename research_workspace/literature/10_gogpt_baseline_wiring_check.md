VERDICT: FAIL

# GO-GPT / BioReason-Pro baseline wiring check

Scope: verify whether the GO-GPT baseline comparison (the single most emphasized
complaint from the project owner) is actually wired into the real executable path
of `main.py --scenario full` / `--scenario full_lora`, or whether it is dead code
that never fires in a real run.

## 1. pipeline/baselines_gogpt.py (read in full)

This module is real, substantive code, not a stub:

- `load_gogpt_predictor(cfg, device)` tries three loading strategies in order:
  1. an installed `gogpt` pip package (documented as not existing on PyPI;
     verified by the module's own investigation notes, 2026-11-22),
  2. `transformers.AutoModelForCausalLM(..., trust_remote_code=True)` against
     `wanglab/gogpt` on the HF Hub (documented as failing because the Hub repo
     ships a raw `model.ckpt` + YAML/JSON artifacts, not a transformers-format
     checkpoint),
  3. the vendored source at `vendor/gogpt/gogpt/` via `_try_vendored_gogpt`,
     which stubs `sys.modules["gogpt"]` to dodge an eager `pytorch_lightning`
     import in `gogpt/__init__.py`, then calls
     `GOGPTPredictor.from_pretrained(repo_id, device=..., verbose=True)`.
- If none of the three works, it raises `GoGptUnavailableError` with all three
  failure reasons -- it does not fabricate scores.
- `score_gogpt_baseline(...)` runs the loaded predictor over `sequences`,
  binarizes true/predicted GO-id sets with `binarize_go_ids` (imported from
  `pipeline.evaluate`), and scores overall + per-identity-bin with the same
  metric_fns convention `pipeline/evaluate.py` uses elsewhere.

Conclusion for this step: the module is a real, working implementation path,
not dead/mock code, when it IS invoked.

## 2. pipeline/evaluate.py -- every "gogpt" reference (grep -n -i gogpt)

```
559:    param) extras needed by the diamond_transfer/stle/blend/gogpt scorers
735:    gogpt_requested = "gogpt" in ((cfg.get("eval", {}) or {}).get("baselines") or []) if cfg else False
736:    if gogpt_requested and split.get("sequences"):
738:            from pipeline.baselines_gogpt import score_gogpt_baseline, GoGptUnavailableError
740:            print(f"[evaluate] gogpt_baseline: SKIPPED (pipeline.baselines_gogpt not importable: {exc})")
748:            bins_for_gogpt = identity_bin_per_row if identity_bin_per_row is not None else ["no_hit"] * len(split["sequences"])
750:                gogpt_result = score_gogpt_baseline(
752:                    identity_bins=bins_for_gogpt, cfg=cfg, device=device,
755:                results["gogpt_baseline"] = dict(gogpt_result["overall"])
756:                results["gogpt_baseline"]["_by_identity_bin"] = gogpt_result.get("by_identity_bin")
757:            except GoGptUnavailableError as e:
758:                print(f"[evaluate] gogpt baseline SKIPPED: {e}")
760:                print(f"[evaluate] gogpt_baseline: SKIPPED (unexpected failure: {exc})")
763:            "[evaluate] gogpt_baseline: SKIPPED (cfg['eval']['baselines'] does not list 'gogpt', "
891:    never a crash. `device` is optional, needed only by the stle/gogpt scorers.
```

**The exact gating condition** (line 735-736):

```python
gogpt_requested = "gogpt" in ((cfg.get("eval", {}) or {}).get("baselines") or []) if cfg else False
if gogpt_requested and split.get("sequences"):
```

If `"gogpt"` is not a member of `cfg["eval"]["baselines"]`, the entire block is
skipped and this line prints instead (line 762-765):

```
[evaluate] gogpt_baseline: SKIPPED (cfg['eval']['baselines'] does not list 'gogpt',
or this split has no raw sequences)
```

So whether GO-GPT ever runs is controlled by **one single list membership
test against `cfg["eval"]["baselines"]`** -- i.e. entirely by
`configs/phase1.yaml`.

## 3. configs/phase1.yaml (read in full) -- does any scenario include "gogpt"?

Top-level default (line 56-59):

```yaml
eval:
  metrics: [fmax, smin, aupr, auc, mcc]
  baselines: [mean_pool, triv3]   # mandatory -- see GUARDRAILS.md
  cafaeval: true
```

`"gogpt"` is **not** in this list.

Checked every scenario block for an `eval.baselines` override:

- `scenarios.smoke` (lines 62-73): overrides `data.debug_max_rows`,
  `data.split.allow_random_fallback`, `train.batch_size`, `train.epochs`,
  `train.output_dir`. **No `eval` key at all.**
- `scenarios.full` (lines 75-84): overrides `data.debug_max_rows`,
  `train.output_dir`. **No `eval` key at all.**
- `scenarios.full_lora` (lines 86-99): overrides `data.debug_max_rows`,
  `encoder.peft`, `train.output_dir`. **No `eval` key at all.**

Since `pipeline.config.load_config` deep-merges `scenarios[<name>]` over the
top-level defaults, and none of `smoke`/`full`/`full_lora` touches
`eval.baselines`, **all three scenarios resolve to
`eval.baselines == [mean_pool, triv3]`** -- `"gogpt"` is absent in every case,
including the two real-run scenarios (`full`, `full_lora`).

The `# mandatory -- see GUARDRAILS.md` comment on that line refers only to
`mean_pool`/`triv3` (confirmed: `research_workspace/GUARDRAILS.md` and
`research_workspace/design_notes/*.md` do not reference `gogpt` as a mandatory
baseline requirement).

## 4. main.py -- does the evaluate stage get the loaded config unmodified?

```
102:    cfg = load_config(args.config, scenario=args.scenario, overrides=args.override)
...
198:    banner(8, "Evaluate against mandatory baselines (mean-pool, TRIV-3)")
200:        from pipeline.evaluate import run_evaluation
202:        metrics = run_evaluation(model, features, cfg, out_dir, splits=splits, device=device) if model is not None else None
```

`cfg` from line 102 (the same object produced by `load_config`, with
`scenario=args.scenario` applied) is passed straight into `run_evaluation` at
line 202 with no copy/mutation of `cfg["eval"]["baselines"]` in between. The
stage 8 banner text itself ("Evaluate against mandatory baselines (mean-pool,
TRIV-3)") already telegraphs that GO-GPT was never part of the intended
mandatory set at the call site either.

Confirms: whatever `eval.baselines` resolves to in step 3 (`[mean_pool,
triv3]`, no `gogpt`) is exactly what reaches `evaluate.py`'s gating check in
step 2. No intermediate stage adds `"gogpt"` to the list.

## 5. vendor/gogpt/ -- real vendored source or a stub?

```
vendor/gogpt/README_VENDORED.md
vendor/gogpt/gogpt/inference.py
vendor/gogpt/gogpt/__init__.py
vendor/gogpt/gogpt/config/model_config.py
vendor/gogpt/gogpt/utils/organism_mapper.py
vendor/gogpt/gogpt/models/gogpt.py
vendor/gogpt/gogpt/models/gogpt_lightning.py
vendor/gogpt/gogpt/data/tokenizer.py
vendor/gogpt/gogpt/data/dataset.py
vendor/gogpt/gogpt/data/preprocessing_utils.py
```

`README_VENDORED.md` states this is a verbatim `cp -r` of
`gogpt/src/gogpt/` from a local checkout of `github.com/bowang-lab/BioReason-Pro`'s
`gogpt/` subtree, copied in on 2026-11-22; no checkpoint weights vendored
(downloaded from the HF Hub at runtime by `GOGPTPredictor.from_pretrained`).

`gogpt/inference.py`'s `GOGPTPredictor` class is a real loader, not a mock:
`from_pretrained` does genuine `huggingface_hub.hf_hub_download` calls for
`model.ckpt`/`config.yaml`/`tokenizer_info.json`/`go_tokenizer.json`/
`organism_mapper.json`, builds a real `GOGPTConfig`/`GOGPT` model, loads the
checkpoint `state_dict` with `strict=False`, and `predict()` runs real
beam-search generation (`model.generate_beam_search`) per GO aspect
(MF/BP/CC) followed by real token-to-GO-id decoding (`_decode_tokens`). This
is a legitimate, non-trivial inference implementation.

Conclusion for this step: the vendored package is real, working source, not
a stub.

## 6. Actual run outputs on disk -- does any existing run already have a gogpt row?

Found two `eval_metrics.json` files:

```
/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_smoke/eval_metrics.json
/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/phase1_full/eval_metrics.json
```

`grep -i gogpt` on both returns **no matches** (exit code 1, i.e. not found)
in either file.

Checked the full run logs for the `[evaluate] gogpt_baseline: SKIPPED` message
the code would print when the gate fails:

- `runs/phase1_full.log` (mtime 2026-11-22 14:51) and `runs/phase1_full/eval_metrics.json`
  (mtime 16:13) **predate** `pipeline/baselines_gogpt.py` (mtime 18:06) and the
  current `pipeline/evaluate.py` (mtime 18:55) entirely -- this completed run's
  evaluate stage ran an older version of `evaluate.py` that didn't contain the
  gogpt-gating block at all, which is why even the SKIPPED print is absent
  from the log (not just the result).
- `runs/logs/full_run.log` (18:51) -- also predates the 18:55 evaluate.py.
- `runs/logs/full_run2.log` (ends 19:23) and `runs/logs/full_run3.log` (ends
  20:11) -- these postdate the current evaluate.py, but neither log reaches
  the evaluate stage at all: both logs end mid-`[alignment]` (RAFT sample_candidates
  loop, stage 7 in main.py, before stage 8's evaluate banner). No `[evaluate]`
  lines of any kind appear in either file (`grep -n "\[evaluate\]"` returns
  nothing), meaning these runs were still in progress / did not complete
  through evaluation.

Conclusion for this step: **no run that has ever actually produced
eval_metrics.json has attempted the GO-GPT baseline**, and no run that used the
current gogpt-aware `evaluate.py` has gotten far enough to reach the evaluate
stage at all. Confirms there is zero gogpt evidence anywhere in the output
corpus, consistent with the config-level finding in step 3.

## 7. Verdict and exact fix needed

**GO-GPT is NOT enabled in the config that `main.py --scenario full` or
`--scenario full_lora` would actually use.** The prior investigation's
expectation is confirmed, not refuted: the baseline-scoring code
(`pipeline/baselines_gogpt.py`) and the vendored real predictor
(`vendor/gogpt/`) both exist and are functionally real, but
`pipeline/evaluate.py`'s only gate on running them --
`"gogpt" in cfg["eval"]["baselines"]` -- is false for every scenario in
`configs/phase1.yaml`, because the single top-level `eval.baselines` list
(inherited unchanged by `full` and `full_lora`, since neither scenario
overrides `eval`) never lists it. This is dead code from the point of view of
any run anyone would actually execute: real implementation, zero execution
path into it.

**Exact one-line config change needed** (in
`/home/aj0486@students.ad.unt.edu/Ontologue/configs/phase1.yaml`, line 58):

Current line:
```yaml
  baselines: [mean_pool, triv3]   # mandatory -- see GUARDRAILS.md
```

Should become:
```yaml
  baselines: [mean_pool, triv3, gogpt]   # mandatory -- see GUARDRAILS.md
```

Because this is the single shared top-level `eval.baselines` default and none
of `smoke`/`full`/`full_lora` overrides `eval` at all, this one-line change is
sufficient by itself to make `gogpt_requested` evaluate to `True` for every
scenario, including `full` and `full_lora` -- no other file needs to change
for the gate to flip. (Separately, actually getting a non-`GoGptUnavailableError`
result out of `score_gogpt_baseline` at runtime still depends on the HF Hub
download of `wanglab/gogpt`'s ~3.18GB `model.ckpt` plus ESM2-3B succeeding
within this environment's disk/cache constraints -- see
`pipeline/baselines_gogpt.py`'s module docstring -- but that is a runtime/
infra concern, not a wiring concern, and is explicitly out of scope for this
verification task.)

This config fix was intentionally NOT made by this verification task, per
instructions -- it is left for a separate wave to apply.
