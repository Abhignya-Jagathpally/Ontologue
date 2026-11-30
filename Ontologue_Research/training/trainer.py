"""Fit HierarchyRefinement with masked branch BCE."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.refinement import HierarchyRefinement, masked_branch_loss


def train_refinement(parents, train_pack, cfg, device, out: Path):
    """train_pack keys: baseline[N,T], features[N,T,F], reliability[N,T], targets[N,T], observed[N,T]."""
    model = HierarchyRefinement(parents, cfg["feature_dim"], cfg.get("max_odds", 4.0)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0))
    N = train_pack["baseline"].shape[0]
    history = []
    rng = np.random.default_rng(cfg.get("seed", 17))
    for ep in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(N)
        total = 0.0
        steps = 0
        for start in range(0, N, cfg["batch"]):
            ids = order[start : start + cfg["batch"]]
            if not train_pack["observed"][ids].any():
                continue
            b = torch.as_tensor(train_pack["baseline"][ids], device=device)
            x = torch.as_tensor(train_pack["features"][ids], device=device)
            r = torch.as_tensor(train_pack["reliability"][ids], device=device)
            y = torch.as_tensor(train_pack["targets"][ids], device=device)
            m = torch.as_tensor(train_pack["observed"][ids], device=device)
            opt.zero_grad(set_to_none=True)
            _, q, _ = model(b, x, r)
            loss = masked_branch_loss(q, y, m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1
        mean = total / max(steps, 1)
        history.append({"epoch": ep + 1, "train_masked_bce": mean})
        print(f"[refine] epoch={ep+1} train_masked_bce={mean:.6f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "hierarchy_refinement.pt"
    torch.save({"state_dict": model.state_dict(), "parents": parents, "feature_dim": cfg["feature_dim"], "max_odds": cfg.get("max_odds", 4.0)}, ck)
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return model, history, ck
