"""Phase II Ontologue website duplicate.

Mirrors the hosted Ontologue UX (landing page, HTML form, JSON API, TSV download)
but serves Ontologue_Research predictors. The live HiGO-R2 site under PFA is never
imported or modified.
"""
from __future__ import annotations

import argparse
import html
import os
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from .engine import ServingEngine, load_config, ASPECTS
from .parse import parse_fasta, validate

MAX_SEQS, MAX_LEN = 20, 5000
ORGANISMS = [
    ("9606", "Human (9606)"),
    ("10090", "Mouse (10090)"),
    ("10116", "Rat (10116)"),
    ("7955", "Zebrafish (7955)"),
    ("7227", "Fruit fly (7227)"),
    ("559292", "Yeast S288c (559292)"),
    ("83333", "E. coli K-12 (83333)"),
    ("3702", "Arabidopsis (3702)"),
    ("other", "Other (enter id)"),
]
ASPECT_NAMES = {"MF": "Molecular function", "BP": "Biological process", "CC": "Cellular component"}
EXAMPLE = (
    ">example OX=9606\n"
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAI"
    "NNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQH"
)

BRAND = "Ontologue"
SITE_TAG = "Research"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "serve.yaml"

app = FastAPI(title=f"{BRAND} {SITE_TAG} GO-term predictor")
STATE: dict = {"engine": None, "config_path": str(DEFAULT_CONFIG)}
LOCK = threading.Lock()
TSV_CACHE: "OrderedDict[str, str]" = OrderedDict()

CSS = """
.tldr{background:#fff;border:1px solid var(--line);border-left:5px solid var(--teal);border-radius:16px;padding:20px 24px;font-size:16.5px;line-height:1.6;color:var(--ink);max-width:1000px}
:root{--ink:#1f2a2e;--muted:#5f6b70;--bg:#fbfaf7;--teal:#2a7f72;--teal-d:#1f6156;--mint:#e4f2ee;--lav:#ecebf8;
--peach:#fcefe5;--line:#e7e4dd;--mf:#5b7fd6;--bp:#3aa68a;--cc:#e08a4c;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;margin:0;background:var(--bg);
color:var(--ink);-webkit-font-smoothing:antialiased;line-height:1.55}
a{color:inherit}
nav{position:sticky;top:0;z-index:10;display:flex;justify-content:space-between;align-items:center;padding:16px 6vw;
background:rgba(251,250,247,.86);backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
nav .logo{font-family:var(--serif);font-weight:600;font-size:22px;text-decoration:none;color:var(--ink)}
nav .logo b{color:var(--teal)}nav .links a{margin-left:26px;font-size:14px;text-decoration:none;color:var(--muted)}
nav .links a:hover{color:var(--teal)}
.badge{display:inline-block;margin-left:10px;font-size:11px;font-weight:700;letter-spacing:.04em;color:var(--teal-d);
background:var(--mint);padding:4px 10px;border-radius:999px;vertical-align:middle}
.hero{padding:clamp(60px,10vh,120px) 6vw clamp(50px,8vh,90px);position:relative;overflow:hidden;
background:radial-gradient(1100px 520px at 85% 10%,#e2f1ec 0,rgba(226,241,236,0) 60%),
radial-gradient(800px 480px at 5% 100%,#efedf9 0,rgba(239,237,249,0) 60%),var(--bg)}
.hero .kicker{display:inline-block;background:var(--mint);color:var(--teal-d);font-weight:600;font-size:13px;
padding:6px 14px;border-radius:999px}
.hero h1{font-family:var(--serif);font-size:clamp(40px,5.8vw,80px);line-height:1.04;font-weight:600;
letter-spacing:-.015em;margin:22px 0 22px;max-width:16ch}.hero h1 em{color:var(--teal);font-style:italic}
.hero p.lede{font-size:clamp(17px,1.45vw,20px);color:var(--muted);max-width:48ch;margin:0 0 32px}
.cta{display:inline-block;background:var(--teal);color:#fff;font-weight:600;padding:14px 28px;border-radius:999px;
text-decoration:none;font-size:15px;border:0;cursor:pointer;box-shadow:0 10px 24px -12px rgba(42,127,114,.6);
transition:transform .15s,background .15s}.cta:hover{transform:translateY(-1px);background:var(--teal-d)}
.cta.ghost{background:#fff;color:var(--teal-d);border:1px solid #cfe3dd;box-shadow:none;margin-left:10px}
section.block{padding:clamp(70px,10vh,120px) 6vw}
section.block h2{font-family:var(--serif);font-size:clamp(30px,3.8vw,50px);font-weight:600;line-height:1.1;
letter-spacing:-.01em;margin:8px 0 14px;max-width:24ch}
section.block .sub{font-size:18px;max-width:62ch;color:var(--muted);margin:0 0 40px}
.eyebrow{font-weight:600;font-size:13px;color:var(--teal);letter-spacing:.04em}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}
.cards article{background:#fff;border:1px solid var(--line);border-radius:22px;padding:30px 28px 32px}
.cards article .n{width:44px;height:44px;border-radius:14px;display:flex;align-items:center;justify-content:center;
font-weight:700;color:var(--teal-d);background:var(--mint)}
.cards article:nth-child(2) .n{background:var(--lav);color:#4b47a3}
.cards article:nth-child(3) .n{background:var(--peach);color:#a2582a}
.cards article h3{font-family:var(--serif);font-size:23px;line-height:1.2;font-weight:600;margin:18px 0 10px}
.cards article p{color:var(--muted);margin:0;font-size:15px}
.soft{background:linear-gradient(180deg,#f4f8f6 0,#fbfaf7 100%)}
.versus{display:grid;grid-template-columns:1.15fr 1fr;gap:34px;align-items:start}
.vtable{width:100%;border-collapse:separate;border-spacing:0;font-size:15px;background:#fff;border:1px solid var(--line);
border-radius:18px;overflow:hidden}.vtable th,.vtable td{padding:13px 16px;border-bottom:1px solid var(--line);text-align:left}
.vtable tr:last-child td{border-bottom:0}.vtable th{font-size:12px;color:var(--muted);font-weight:600;background:#faf9f6}
.vtable td.us{font-weight:700;color:var(--teal-d)}.vtable tr.hl td{background:#f0f8f5}
.limits{background:#fff;border:1px solid var(--line);border-radius:22px;padding:28px 28px}
.limits h3{margin:0 0 10px;font-family:var(--serif);font-weight:600;font-size:22px}
.limits p{color:var(--muted);margin:0 0 10px}.limits b{color:var(--teal-d)}
.run{background:linear-gradient(180deg,#eef6f3 0,#f6f4fb 100%)}
.panel{background:#fff;border:1px solid var(--line);border-radius:24px;padding:28px;
box-shadow:0 30px 60px -40px rgba(31,42,46,.35)}
.panel label{font-weight:600;font-size:14px;color:var(--ink)}
textarea{width:100%;height:200px;margin-top:10px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;
padding:14px 16px;border:1px solid #dcd8cf;border-radius:16px;background:#fafaf8;color:var(--ink);resize:vertical}
textarea:focus,select:focus,input:focus{outline:2px solid #9fd0c4;outline-offset:1px}
select,input[type=text]{padding:11px 14px;font-size:14px;border:1px solid #dcd8cf;border-radius:999px;background:#fff;
color:var(--ink)}.row{display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin-top:16px}
.hint{color:var(--muted);font-size:13px}.linkbtn{background:none;border:0;color:var(--teal);cursor:pointer;font-size:13px;
text-decoration:underline;padding:0}
footer{padding:40px 6vw;font-size:13px;color:var(--muted);border-top:1px solid var(--line);background:#f6f5f1}
footer b{color:var(--ink)}
main.res{max-width:1120px;margin:0 auto;padding:40px 28px 80px}
.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:24px 26px;margin-bottom:20px}
.card h2{font-family:var(--serif);font-size:26px;font-weight:600;margin:0 0 4px}
.card h3{font-size:15px;font-weight:600;margin:22px 0 6px;color:var(--teal-d)}
.muted{color:var(--muted);font-size:13px}.err{background:#fff3f1;border-color:#f3c9c1;color:#7a2e22}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 12px}th,td{text-align:left;padding:6px 8px;
border-bottom:1px solid #efece6;vertical-align:middle}th{font-size:12px;color:var(--muted);font-weight:600}
td.go{white-space:nowrap;font-family:ui-monospace,Menlo,Consolas,monospace}
.card a{color:var(--teal-d);text-decoration:none}.card a:hover{text-decoration:underline}
.bar{background:#f0eee9;border-radius:99px;width:170px;height:9px;display:inline-block;vertical-align:middle;
margin-right:8px}.bar span{display:block;height:9px;border-radius:99px;background:var(--bp)}
.MF .bar span{background:var(--mf)}.BP .bar span{background:var(--bp)}.CC .bar span{background:var(--cc)}
.note{background:#fff8e8;border:1px solid #f1dfb2;padding:10px 12px;border-radius:12px;font-size:13px;margin:10px 0}
details summary{cursor:pointer;font-size:13px;color:var(--teal-d)}.dl{font-weight:600}
.hero .helix{position:absolute;right:2vw;top:clamp(30px,6vh,70px);width:40vw;max-width:520px;pointer-events:none}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;padding:0 6vw;margin-top:-10px;position:relative}
.stats div{background:#fff;border:1px solid var(--line);border-radius:20px;padding:24px 24px 26px;
box-shadow:0 18px 40px -30px rgba(31,42,46,.35)}
.stats b{display:block;font-family:var(--serif);font-size:clamp(30px,3.4vw,46px);font-weight:600;color:var(--teal)}
.stats span{font-size:14px;color:var(--muted);display:block;margin-top:4px}
.steps{display:flex;flex-direction:column;align-items:stretch;gap:0}
.step{background:#fff;border:1px solid var(--line);border-radius:22px;padding:24px 26px;display:grid;
grid-template-columns:260px 1fr;gap:26px;align-items:center;box-shadow:0 20px 44px -36px rgba(31,42,46,.35)}
.step .art svg{width:100%;height:auto;display:block}.step h3{font-family:var(--serif);font-weight:600;font-size:22px;
margin:4px 0 8px}.step p{margin:0 0 8px;color:var(--muted);font-size:15px}.step p.tech{font-size:12.5px;color:#7d8a8e;
border-top:1px dashed var(--line);padding-top:8px;margin-top:10px}
.stag{display:inline-block;font-size:12px;font-weight:700;color:var(--teal-d);background:var(--mint);padding:3px 10px;
border-radius:999px}
.step.input,.step.output{display:block}.step.input .stag,.step.output .stag{margin-bottom:12px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.pair .step{grid-template-columns:1fr;gap:12px}
.pair .step .art{max-width:280px}.pair .step:nth-child(2) .stag{background:var(--lav);color:#4b47a3}
.step.wide:nth-of-type(1) .stag{background:var(--peach)}
.seqbox{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px;line-height:1.7;word-break:break-all;
background:#fafaf8;border:1px solid var(--line);border-radius:14px;padding:12px 14px}
.seqhdr{display:block;color:#7d8a8e;font-size:12px;margin-bottom:2px}
.legend{font-size:12.5px;color:var(--muted);margin:10px 0 0}
.arrow1{width:2px;height:34px;background:linear-gradient(#cfdcd8,#9db3ad);margin:0 auto;position:relative}
.arrow1:after{content:"";position:absolute;left:-5px;bottom:-2px;border:6px solid transparent;border-top-color:#9db3ad}
.arrow2{display:grid;grid-template-columns:1fr 1fr;height:34px}.arrow2 span{width:2px;height:34px;margin:0 auto;
background:linear-gradient(#cfdcd8,#9db3ad)}
.obars{display:grid;gap:10px;max-width:720px}.obar{display:grid;grid-template-columns:minmax(180px,330px) 1fr 44px;gap:12px;
align-items:center;font-size:14px}.obar .b{background:#f0eee9;border-radius:99px;height:10px}.obar .b span{display:block;
height:10px;border-radius:99px}.obar.MF .b span{background:var(--mf)}.obar.BP .b span{background:var(--bp)}
.obar.CC .b span{background:var(--cc)}.obar .v{font-weight:600;color:var(--ink)}
i.dot{display:inline-block;width:10px;height:10px;border-radius:50%;vertical-align:middle}i.dot.MF{background:var(--mf)}
i.dot.BP{background:var(--bp)}i.dot.CC{background:var(--cc)}
.flow{stroke-dasharray:5 7;animation:flow 1.6s linear infinite}@keyframes flow{to{stroke-dashoffset:-24}}
.pulse{animation:pulse 3s ease-in-out infinite}@keyframes pulse{50%{opacity:.4}}
@media (prefers-reduced-motion:reduce){.flow,.pulse{animation:none}}
@media (max-width:900px){.stats{grid-template-columns:repeat(2,1fr)}.cards,.versus{grid-template-columns:1fr}
.hero .helix{opacity:.25;width:90vw}.cta.ghost{margin:10px 0 0}
.step{grid-template-columns:1fr}.pair{grid-template-columns:1fr}.arrow2{grid-template-columns:1fr}
.arrow2 span:last-child{display:none}}
"""


def engine() -> ServingEngine:
    if STATE["engine"] is None:
        cfg = load_config(STATE["config_path"])
        STATE["engine"] = ServingEngine(cfg)
        STATE["engine"].load()
    return STATE["engine"]


NAV = f"""<nav><a class="logo" href="/">{BRAND}<b>.</b><span class="badge">{SITE_TAG}</span></a>
<div class="links"><a href="/#what">Background</a><a href="/#get">What you get</a>
<a href="/#how">How it works</a><a href="/#scores">Scores</a><a href="/#results">Results</a>
<a href="/#limits">Reliability</a><a href="/#run">Run it</a></div></nav>"""

FOOTER = f"""<footer><b>{BRAND} {SITE_TAG}</b> serves the locked Ontologue_Research contemporary predictor. The original
public Ontologue site is unchanged. <b>SOTA is not established.</b> Predictions are computational hypotheses.</footer>"""


def page(body: str, title: str = f"{BRAND} {SITE_TAG} | protein function prediction") -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body>
{NAV}<main class="res">{body}</main>{FOOTER}</body></html>"""
    )


def form_html(fasta: str = "", taxon_choice: str = "9606", taxon_other: str = "", errors: list[str] | None = None) -> str:
    opts = "".join(
        f'<option value="{v}"{" selected" if v == taxon_choice else ""}>{html.escape(n)}</option>'
        for v, n in ORGANISMS
    )
    err = ""
    if errors:
        err = (
            '<div class="card err"><b>Fix these and run again</b><ul>'
            + "".join(f"<li>{html.escape(e)}</li>" for e in errors)
            + "</ul></div>"
        )
    example_js = html.escape(EXAMPLE.replace("\n", "\\n"), quote=True)
    return f"""{err}<div class="panel"><form method="post" action="/predict">
<label for="fasta">Protein sequence or FASTA</label>
<textarea id="fasta" name="fasta" spellcheck="false" placeholder="{html.escape(EXAMPLE)}">{html.escape(fasta)}</textarea>
<p class="hint">Up to {MAX_SEQS} sequences, {MAX_LEN:,} residues each. Amino-acid letters only. A header with
OX=&lt;taxon id&gt; sets that record's organism. <button type="button" class="linkbtn"
onclick="document.getElementById('fasta').value='{example_js}'">Load an example (human HRAS G-domain)</button></p>
<div class="row"><label for="taxon_choice">Organism</label><select id="taxon_choice" name="taxon_choice">{opts}</select>
<input type="text" id="taxon_other" name="taxon_other" size="12" value="{html.escape(taxon_other)}"
placeholder="other taxon id" aria-label="other NCBI taxon id">
<button class="cta" type="submit">Predict functions</button></div>
<p class="hint">Inference runs homology search over the locked training references plus frozen ESM-2
encoding. Expect longer latency on the first request while models warm.</p></form></div>"""


HERO_ART = """<svg class="helix" viewBox="0 0 600 600" aria-hidden="true">
<g stroke="#cfdcd8" stroke-width="1.5" fill="none">
<path d="M300 60 L180 190 M300 60 L420 190 M180 190 L110 330 M180 190 L260 330 M420 190 L340 330 M420 190 L500 330
M260 330 L200 470 M260 330 L330 470 M340 330 L330 470 M500 330 L470 470 M110 330 L200 470"/></g>
<g stroke="#2a7f72" stroke-width="2.5" fill="none" class="flow"><path d="M300 60 L180 190 L260 330 L330 470"/></g>
<g fill="#ffffff" stroke="#b9cbc5" stroke-width="2">
<circle cx="300" cy="60" r="14"/><circle cx="180" cy="190" r="14"/><circle cx="420" cy="190" r="12"/>
<circle cx="110" cy="330" r="10"/><circle cx="260" cy="330" r="14"/><circle cx="340" cy="330" r="10"/>
<circle cx="500" cy="330" r="10"/><circle cx="200" cy="470" r="9"/><circle cx="330" cy="470" r="16"/>
<circle cx="470" cy="470" r="9"/></g>
<g fill="#2a7f72"><circle cx="300" cy="60" r="7"/><circle cx="180" cy="190" r="7"/><circle cx="260" cy="330" r="7"/>
<circle cx="330" cy="470" r="9" class="pulse"/></g>
<text x="352" y="476" fill="#1f6156" font-size="15" font-family="ui-monospace,Menlo,monospace">GO:0003924</text>
<text x="322" y="66" fill="#7d8a8e" font-size="13" font-family="ui-monospace,Menlo,monospace">molecular_function</text>
</svg>"""

SEQ_DEMO = (
    "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYRE"
    "QIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQH"
)

DOODLE_RELATIVES = """<svg viewBox="0 0 260 170" aria-hidden="true">
<line x1="130" y1="92" x2="46" y2="40" stroke="#2a7f72" stroke-width="8" stroke-linecap="round"/>
<line x1="130" y1="92" x2="222" y2="50" stroke="#2a7f72" stroke-width="3.5" stroke-linecap="round" opacity=".8"/>
<line x1="130" y1="92" x2="204" y2="150" stroke="#2a7f72" stroke-width="1" stroke-linecap="round" opacity=".55"
stroke-dasharray="3 4"/>
<circle cx="130" cy="92" r="22" fill="#2a7f72"/><text x="130" y="96" text-anchor="middle" fill="#fff" font-size="11"
font-weight="700">query</text>
<circle cx="46" cy="40" r="18" fill="#e4f2ee" stroke="#2a7f72" stroke-width="2"/>
<text x="46" y="44" text-anchor="middle" font-size="10" font-weight="700" fill="#1f6156">99%</text>
<circle cx="222" cy="50" r="16" fill="#e4f2ee" stroke="#2a7f72" stroke-width="1.5"/>
<text x="222" y="54" text-anchor="middle" font-size="10" font-weight="700" fill="#1f6156">94%</text>
<circle cx="204" cy="150" r="14" fill="#f3f1ec" stroke="#b9cbc5" stroke-width="1.5"/>
<text x="204" y="154" text-anchor="middle" font-size="10" fill="#5f6b70">80%</text>
<text x="14" y="80" font-size="10" fill="#5f6b70">w ∝ bits·exp(Δid/5)</text>
<text x="168" y="88" font-size="10" fill="#5f6b70">weaker</text>
<text x="120" y="160" font-size="10" fill="#5f6b70">weak</text></svg>"""

DOODLE_LANGUAGE = """<svg viewBox="0 0 260 170" aria-hidden="true">
<rect x="18" y="22" width="224" height="28" rx="10" fill="#ecebf8"/>
<text x="130" y="40" text-anchor="middle" font-size="12" font-weight="700" fill="#4b47a3">ESM-2 650M (frozen)</text>
<text x="130" y="72" text-anchor="middle" font-size="11" fill="#5f6b70">residue embeddings → mean pool</text>
<g font-size="11" font-family="ui-monospace,Menlo,monospace" fill="#1f6156">
<text x="28" y="108">M</text><text x="48" y="108">T</text><text x="68" y="108">E</text>
<text x="88" y="108">Y</text><text x="108" y="108">K</text><text x="128" y="108">L</text>
<text x="148" y="108">…</text></g>
<path d="M40 116 L40 136 L220 136" stroke="#9db3ad" fill="none" stroke-width="2"/>
<rect x="64" y="124" width="132" height="22" rx="11" fill="#e4f2ee"/>
<text x="130" y="139" text-anchor="middle" font-size="11" font-weight="700" fill="#1f6156">1280-d vector</text>
</svg>"""

DOODLE_FUSION = """<svg viewBox="0 0 260 170" aria-hidden="true">
<g font-size="10.5">
<rect x="8" y="28" width="118" height="26" rx="13" fill="#e4f2ee"/><text x="67" y="45" text-anchor="middle"
fill="#1f6156" font-weight="700">homology transfer</text>
<rect x="8" y="74" width="118" height="26" rx="13" fill="#ecebf8"/><text x="67" y="91" text-anchor="middle"
fill="#4b47a3" font-weight="700">neural GO head</text>
<rect x="8" y="120" width="118" height="26" rx="13" fill="#f3f1ec"/><text x="67" y="137" text-anchor="middle"
fill="#5f6b70">per-term max()</text></g>
<g stroke="#9db3ad" stroke-width="1.6" fill="none"><path d="M126 41 C150 41 150 85 172 85"/>
<path d="M126 87 C146 87 150 85 172 85"/><path d="M126 133 C150 133 150 85 172 85"/></g>
<rect x="172" y="63" width="80" height="44" rx="14" fill="#fcefe5"/><text x="212" y="83" text-anchor="middle"
font-size="11" font-weight="700" fill="#a2582a">s(term)</text><text x="212" y="98" text-anchor="middle" font-size="10"
fill="#a2582a">in [0,1]</text></svg>"""

DOODLE_CLOSURE = """<svg viewBox="0 0 260 170" aria-hidden="true">
<g font-size="11" font-weight="600">
<rect x="58" y="10" width="144" height="30" rx="15" fill="#eef4f8"/><text x="130" y="30" text-anchor="middle"
fill="#3b6a8a">catalytic activity</text>
<rect x="50" y="68" width="160" height="30" rx="15" fill="#eef4f8"/><text x="130" y="88" text-anchor="middle"
fill="#3b6a8a">hydrolase activity</text>
<rect x="62" y="126" width="136" height="30" rx="15" fill="#2a7f72"/><text x="130" y="146" text-anchor="middle"
fill="#fff">GTPase activity</text></g>
<g stroke="#9db3ad" stroke-width="2" fill="none"><path d="M130 124 L130 102"/><path d="M124 108 L130 100 L136 108"/>
<path d="M130 66 L130 44"/><path d="M124 50 L130 42 L136 50"/></g>
<text x="208" y="88" font-size="10" fill="#5f6b70">is_a</text><text x="208" y="30" font-size="10"
fill="#5f6b70">is_a</text></svg>"""


def steps_html() -> str:
    def bar(term, asp, v):
        return (
            f'<div class="obar {asp}"><span class="t">{term}</span><span class="b"><span style="width:{v * 100:.0f}%">'
            f'</span></span><span class="v">{v:.2f}</span></div>'
        )

    return f"""
<div class="steps">
<div class="step input"><div class="stag">Input</div>
<div class="seqbox"><span class="seqhdr">&gt;example &nbsp;OX=9606 (Homo sapiens) &nbsp;HRAS G-domain, residues 1–166</span>
{SEQ_DEMO}</div>
<p class="legend">Required: amino-acid sequence (and optional NCBI taxon via OX=). No MSA, structure, or prior GO
annotation is required at inference.</p></div>
<div class="arrow2"><span></span><span></span></div>
<div class="pair">
<div class="step"><div class="art">{DOODLE_RELATIVES}</div><div class="txt"><div class="stag">Stage A</div>
<h3>Homology-based label transfer</h3>
<p>DIAMOND blastp searches the locked contemporary training references (~161k proteins). Up to 50 non-self hits are
kept. Each hit contributes its propagated GO labels with weight proportional to bitscore ×
exp((%identity − best_%identity)/5). Scores are normalised within each GO namespace over annotated neighbours.</p>
<p class="tech">Identity-sharpened kNN transfer; e-value ≤ 1e−3; aspect-normalised votes</p>
</div></div>
<div class="step"><div class="art">{DOODLE_LANGUAGE}</div><div class="txt"><div class="stag">Stage B</div>
<h3>Frozen ESM-2 representation + neural GO head</h3>
<p>The same sequence is encoded with frozen ESM-2 650M (Facebook, UR50D). Non-overlapping windows (≤1022 residues)
yield residue embeddings that are mean-pooled to a 1280-d protein vector. A published deep GO ranking architecture
(adapted input width) is trained with binary cross-entropy on observed labels to score GO terms from that vector.</p>
<p class="tech">Encoder frozen; trainable classification head only; top-k sparse scores ≥ 0.01</p>
</div></div>
</div>
<div class="arrow1"></div>
<div class="step wide"><div class="art">{DOODLE_FUSION}</div><div class="txt"><div class="stag">Stage C</div>
<h3>Evidence combination (selected policy)</h3>
<p>For each GO term the served system takes the element-wise maximum of the neural score and the homology-transfer
score (“dgpro-max”). This policy was chosen on a group-split development screen with fixed thresholds before opening
the external diagnostic set. Definition-conditioned semantic heads were trained as matched challengers and rejected by
the acceptance gates.</p>
<p class="tech">Winner locked in policy_lock.json; semantic accepted = false</p>
</div></div>
<div class="arrow1"></div>
<div class="step wide"><div class="art">{DOODLE_CLOSURE}</div><div class="txt"><div class="stag">Stage D</div>
<h3>True-path / hierarchy closure</h3>
<p>GO is a directed acyclic graph. Predicted scores are max-propagated along is_a and part_of edges within each
namespace so that every ancestor is at least as high as its strongest descendant. Display uses fixed development
thresholds per namespace (MF / BP / CC).</p>
<p class="tech">CAFA-style max propagation; roots suppressed in tables</p>
</div></div>
<div class="arrow1"></div>
<div class="step output"><div class="stag">Output</div><h3>Ranked GO terms in MF, BP, and CC</h3>
<div class="obars">{bar("GTPase activity", "MF", 0.80)}{bar("small GTPase mediated signal transduction", "BP", 0.75)}
{bar("plasma membrane", "CC", 0.63)}</div>
<p class="legend"><i class="dot MF"></i> molecular function &nbsp; <i class="dot BP"></i> biological process &nbsp;
<i class="dot CC"></i> cellular component. Illustrative scores for the HRAS example above—not a measured prediction
from this page load.</p></div>
</div>"""


def landing_html(eng: ServingEngine | None = None) -> str:
    thr = eng.thresholds if eng and eng.loaded else {"MF": 0.61, "BP": 0.54, "CC": 0.60}
    return f"""
<header class="hero">{HERO_ART}
<div class="kicker">Sequence-based GO prediction · Ontologue_Research contemporary track</div>
<h1>Protein function from <em>homology transfer</em> and ESM-2.</h1>
<p class="lede">{BRAND} {SITE_TAG} is a Phase II serving surface for the locked Ontologue_Research contemporary
predictor. It maps a protein sequence to Gene Ontology (GO) terms using frozen ESM-2 embeddings, a trained GO ranking
head, and identity-sharpened homology transfer, followed by hierarchy closure. The original public Ontologue site is
not modified.</p>
<a class="cta" href="#run">Run a sequence</a><a class="cta ghost" href="#how">Method</a>
</header>
<div class="stats">
<div><b>161k</b><span>training references (locked run)</span></div>
<div><b>6,112</b><span>external diagnostic proteins</span></div>
<div><b>0.656</b><span>mean IA-Fmax (served policy)</span></div>
<div><b>false</b><span>SOTA established</span></div>
</div>

<section class="block" id="tldr" style="padding-bottom:0"><div class="tldr"><b>Abstract.</b> <em>We serve the
Ontologue_Research contemporary pipeline end-to-end: BioReason-Pro / GO-GPT-era training acquisition with homology-aware
splits, ESM-2 650M feature extraction, matched neural and homology controls, locked policy selection
(<b>dgpro-max</b>), internal audit, and a public BioReason-Pro 2 diagnostic (n=6,112; historical information-accretion
weights). Under that diagnostic, dgpro-max reaches mean IA-Fmax 0.656 versus GO-GPT ep75 binary at 0.619. This is a
controlled comparison, not an independent temporal SOTA claim. Low sequence identity to the reference set remains the
main reliability limit.</em></div></section>

<section class="block" id="what"><div class="eyebrow">Background</div>
<h2>Gene Ontology prediction</h2>
<div class="versus"><div class="sub" style="margin:0"><p style="margin-top:0">The Gene Ontology provides a controlled
vocabulary in three namespaces: <b>molecular function (MF)</b>, <b>biological process (BP)</b>, and
<b>cellular component (CC)</b>. Terms form a DAG; annotation is multi-label. Evaluation commonly reports Fmax and
information-accretion–weighted IA-Fmax (higher better) and Smin (lower better), which penalise missing or incorrect
specific terms more than broad ones.</p>
<p>Most sequences lack experimental GO labels. Sequence-only predictors are used for triage. Their outputs are
hypotheses: inspect reported homologues and identity before acting on specific terms.</p></div>
<div class="limits"><h3>What this site is</h3>
<p>Phase II of goal.md: a duplicate website over the latest Ontologue_Research model, without disturbing the hosted
original.</p>
<p><b>SOTA established: false.</b> Public diagnostic access and incomplete native comparator coverage forbid an
external ranking claim.</p></div></div></section>

<section class="block soft" id="get"><div class="eyebrow">Outputs</div>
<h2>What a prediction returns</h2>
<div class="cards">
<article><div class="n">1</div><h3>Namespace-stratified GO tables</h3>
<p>MF, BP, and CC terms with names, scores in [0,1], and QuickGO links. Terms at or above locked thresholds are shown
first; lower scores are available under foldouts.</p></article>
<article><div class="n">2</div><h3>Nearest reference hits</h3>
<p>Top DIAMOND hits with percent identity and bitscore (UniProt-linked when accessions resolve), so homology support is
inspectable.</p></article>
<article><div class="n">3</div><h3>Thin-evidence warning + export</h3>
<p>Queries with no hit or best identity &lt; 30% are flagged. Full scores download as TSV; batch calls use
<code>POST /api/predict</code>.</p></article>
</div></section>

<section class="block" id="how"><div class="eyebrow">Method</div>
<h2>Inference pipeline</h2>
<p class="sub">Four stages, identical for every query. Example sequence: human HRAS G-domain (residues 1–166).</p>
{steps_html()}</section>

<section class="block soft" id="scores"><div class="eyebrow">Scores</div>
<h2>Interpreting scores and cut-offs</h2>
<div class="versus"><div class="sub" style="margin:0"><p style="margin-top:0">A score in [0, 1] ranks support for a
term under the combined evidence. It is <b>not</b> a calibrated probability.</p>
<p>Display cut-offs were frozen on the development group-split before external scoring. After hierarchy closure,
prefer the most specific terms that still clear the cut-off.</p></div>
<table class="vtable"><tr><th>namespace</th><th>fixed threshold (locked)</th></tr>
<tr><td>MF</td><td class="us">{thr.get('MF', float('nan')):.2f}</td></tr>
<tr><td>BP</td><td class="us">{thr.get('BP', float('nan')):.2f}</td></tr>
<tr><td>CC</td><td class="us">{thr.get('CC', float('nan')):.2f}</td></tr></table></div></section>

<section class="block" id="results"><div class="eyebrow">Evaluation</div>
<h2>Measured performance (contemporary-01)</h2>
<p class="sub">Official cafaeval means on the BioReason-Pro 2 public diagnostic (6,112 proteins; tier1∪tier2 scored
aspects; historical IA weights). Policy selection did not use this set.</p>
<div class="versus"><div><table class="vtable">
<tr><th>method</th><th>Fmax</th><th>IA-Fmax</th><th>Smin</th></tr>
<tr class="hl"><td class="us">dgpro-max (served)</td><td class="us">0.696</td><td class="us">0.656</td><td class="us">7.98</td></tr>
<tr><td>homology transfer alone</td><td>0.658</td><td>0.622</td><td>8.54</td></tr>
<tr><td>GO-GPT ep75 (binary)</td><td>0.666</td><td>0.619</td><td>9.82</td></tr>
<tr><td>neural GO head alone</td><td>0.626</td><td>0.572</td><td>9.91</td></tr>
<tr><td>ESM embedding kNN</td><td>0.557</td><td>0.498</td><td>11.30</td></tr>
</table>
<p class="hint" style="margin-top:10px">Semantic / definition-conditioned challengers failed the locked acceptance
criteria (semantic accepted = false). IA scope = historical_locked_IA (not a verified CAFA6-IA reproduction). Matched
native GOAlpha / full BioReason-Pro 2 execution and an untouched temporal confirmation cohort remain open.</p></div>
<div class="limits"><h3>Claim boundary</h3>
<p>Homology still dominates when close relatives exist. At low identity, neural scores dominate and error rates rise.</p>
<p><b>SOTA established: false.</b> Diagnostic superiority under one evaluator configuration is not a general ranking
claim.</p>
</div></div></section>

<section class="block soft" id="limits"><div class="eyebrow">Reliability</div>
<h2>When predictions are more / less trustworthy</h2>
<div class="versus"><div class="sub" style="margin:0"><p style="margin-top:0">Primary diagnostic: best reference
percent identity on the result page.</p>
<p><b>≥95%:</b> homology transfer is usually reliable.<br>
<b>50–95%:</b> useful leads; inspect hits before trusting specific terms.<br>
<b>&lt;50% or no hit:</b> treat as hypotheses; sequence-only evidence is weaker.</p></div>
<table class="vtable"><tr><th>evidence regime</th><th>practical reading</th></tr>
<tr><td>close homologues present</td><td class="us">transfer scores carry most signal</td></tr>
<tr><td>only distant hits</td><td>expect more false specifics</td></tr>
<tr><td>no hits</td><td>neural-only; hypothesis-grade</td></tr>
</table></div></section>

<section class="block" id="scope"><div class="eyebrow">Scope &amp; limits</div>
<h2>What is in / out of scope</h2>
<div class="cards">
<article><div class="n">&ndash;</div><h3>Sequence-only inference</h3>
<p>No MSA, experimental/predicted structure, InterPro, literature, PPI, or expression features at serve time.</p></article>
<article><div class="n">&ndash;</div><h3>Locked reference snapshot</h3>
<p>References and labels are those of the contemporary-01 training cohort. Post-cutoff annotations are not ingested
online.</p></article>
<article><div class="n">&ndash;</div><h3>End-to-end research status</h3>
<p>Ontologue_Research contemporary-01 and historical final-01 both completed training→selection→diagnostic evaluation.
goal.md Phase I is not fully exhausted (e.g. instruction/reverse generation, full PEFT/alignment suite, structure/MD
integration remain unfinished).</p></article>
</div></section>

<section class="block run" id="run"><div class="eyebrow">Serve</div>
<h2>Submit a sequence</h2>
<p class="sub">Up to 20 sequences, 5,000 residues each. Compare outputs to known biology; use listed homologues as the
primary sanity check.</p>
{form_html()}</section>"""


def landing_page() -> HTMLResponse:
    eng = STATE["engine"]
    return HTMLResponse(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>{BRAND} {SITE_TAG} | protein function prediction</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body>
{NAV}{landing_html(eng)}{FOOTER}</body></html>"""
    )


def resolve_taxon(choice: str | None, other: str | None):
    if choice and choice != "other":
        return int(choice), []
    other = (other or "").strip()
    if not other:
        return None, []
    if not other.isdigit():
        return None, [f"taxon id must be a number, got {other!r}"]
    return int(other), []


def run_prediction(recs: list[dict]):
    t = time.time()
    with LOCK:
        res = engine().predict(recs)
    return res, time.time() - t


def score_rows(terms: list[dict]) -> str:
    rows = []
    for s in terms:
        w = max(1.0, min(100.0, s["score"] * 100))
        rows.append(
            f'<tr><td class="go"><a href="https://www.ebi.ac.uk/QuickGO/term/{s["term"]}" target="_blank" '
            f'rel="noopener">{s["term"]}</a></td><td>{html.escape(s["name"])}</td>'
            f'<td><span class="bar"><span style="width:{w:.0f}%"></span></span>{s["score"]:.3f}</td></tr>'
        )
    return "".join(rows)


def low_identity_note(r: dict) -> str | None:
    if r["max_identity"] < 0:
        return (
            "No similar annotated protein was found in the locked reference set. "
            "Treat these scores as weak hypotheses."
        )
    if r["max_identity"] < 30:
        return (
            f"The closest annotated match is only {r['max_identity']:.1f}% identical. "
            "Borrowed labels are thin here; prefer caution on specific terms."
        )
    return None


def results_html(results: list[dict], seconds: float, key: str) -> str:
    thr = results[0]["thresholds"] if results else {}
    out = [
        f'<div class="card"><b>{len(results)} protein(s)</b> predicted in {seconds:.1f} s '
        f'(method {html.escape(results[0]["method"]) if results else "?"}). '
        f'<a class="dl" href="/download/{key}">Download all scores (TSV)</a> &nbsp; <a href="/#run">New query</a></div>'
    ]
    for r in results:
        tx = r["taxon"] if r["taxon"] is not None else "not given"
        mid = r["max_identity"]
        mid_s = f"{mid:.1f}%" if mid >= 0 else "none"
        parts = [
            f'<div class="card"><h2>{html.escape(r["id"])}</h2><p class="muted">{r["length"]} residues; taxon '
            f'{tx}; best reference identity {mid_s} (bin {html.escape(r["identity_bin"])}); '
            f'{r["n_hits"]} hits shown</p>'
        ]
        note = low_identity_note(r)
        if note:
            parts.append(f'<div class="note">{html.escape(note)}</div>')
        for asp in ASPECTS:
            cut = thr.get(asp, 0.0)
            above = r["above_threshold"][asp]
            rest = [s for s in r["scores"] if s["aspect"] == asp and s["score"] < cut][:30]
            parts.append(f"<h3>{ASPECT_NAMES[asp]} ({asp}): {len(above)} terms at or above {cut:.2f}</h3>")
            if above:
                parts.append(
                    f'<table class="{asp}"><tr><th>GO term</th><th>name</th><th>score</th></tr>'
                    f"{score_rows(above)}</table>"
                )
            else:
                parts.append('<p class="muted">none above the threshold</p>')
            if rest:
                parts.append(
                    f"<details><summary>next {len(rest)} terms below the threshold</summary>"
                    f'<table class="{asp}"><tr><th>GO term</th><th>name</th><th>score</th></tr>'
                    f"{score_rows(rest)}</table></details>"
                )
        parts.append("<h3>Nearest annotated homologues (DIAMOND)</h3>")
        if r["nearest"]:
            parts.append(
                "<table><tr><th>reference</th><th>set</th><th>identity %</th><th>bitscore</th></tr>"
            )
            for h in r["nearest"]:
                parts.append(
                    f'<tr><td class="go"><a href="https://www.uniprot.org/uniprotkb/{html.escape(h["id"])}" '
                    f'target="_blank" rel="noopener">{html.escape(h["id"])}</a></td>'
                    f'<td>{html.escape(str(h.get("split","")))}</td><td>{h["pident"]:.1f}</td>'
                    f'<td>{h["bits"]:.0f}</td></tr>'
                )
            parts.append("</table>")
        else:
            parts.append('<p class="muted">no hit at e &le; 1e-3</p>')
        parts.append("</div>")
        out.append("".join(parts))
    return "".join(out)


def to_tsv(results: list[dict]) -> str:
    lines = ["protein\tgo_term\tscore\taspect\tterm_name\tmethod"]
    for r in results:
        for s in r["scores"]:
            lines.append(
                f'{r["id"]}\t{s["term"]}\t{s["score"]:.3f}\t{s["aspect"]}\t{s["name"]}\t{r["method"]}'
            )
    return "\n".join(lines) + "\n"


def remember_tsv(results: list[dict]) -> str:
    key = secrets.token_urlsafe(9)
    TSV_CACHE[key] = to_tsv(results)
    while len(TSV_CACHE) > 50:
        TSV_CACHE.popitem(last=False)
    return key


@app.get("/", response_class=HTMLResponse)
def index():
    return landing_page()


@app.get("/health")
def health():
    if STATE["engine"] is None:
        return {"status": "ok", "loaded": False, "sota_established": False}
    return engine().health()


@app.post("/predict", response_class=HTMLResponse)
def predict_form(fasta: str = Form(""), taxon_choice: str = Form("9606"), taxon_other: str = Form("")):
    taxon, errs = resolve_taxon(taxon_choice, taxon_other)
    recs = parse_fasta(fasta, taxon)
    errs += validate(recs, MAX_SEQS, MAX_LEN)
    if errs:
        return page(form_html(fasta, taxon_choice, taxon_other, errs))
    results, dt = run_prediction(recs)
    return page(results_html(results, dt, remember_tsv(results)), f"{BRAND} {SITE_TAG} | results")


@app.get("/download/{key}")
def download(key: str):
    if key not in TSV_CACHE:
        raise HTTPException(404, "unknown or expired result; run the prediction again")
    return PlainTextResponse(
        TSV_CACHE[key],
        media_type="text/tab-separated-values",
        headers={"Content-Disposition": 'attachment; filename="ontologue_research_predictions.tsv"'},
    )


class SeqIn(BaseModel):
    id: str
    seq: str
    taxon: int | None = None


class PredictIn(BaseModel):
    fasta: str | None = None
    sequences: list[SeqIn] | None = None
    taxon: int | None = None
    min_score: float = 0.01


@app.post("/api/predict")
def api_predict(req: PredictIn):
    if req.sequences:
        recs = [
            {
                "id": s.id,
                "seq": "".join(s.seq.split()).upper().rstrip("*"),
                "taxon": s.taxon if s.taxon is not None else req.taxon,
            }
            for s in req.sequences
        ]
    else:
        recs = parse_fasta(req.fasta or "", req.taxon)
    errs = validate(recs, MAX_SEQS, MAX_LEN)
    if errs:
        return JSONResponse({"errors": errs}, status_code=422)
    results, dt = run_prediction(recs)
    for r in results:
        r["scores"] = [s for s in r["scores"] if s["score"] >= req.min_score]
    return {"results": results, "seconds": round(dt, 2), "sota_established": False}


def main(argv: list[str] | None = None):
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--host", default="127.0.0.1", help="default binds locally; use 0.0.0.0 only if intentional")
    ap.add_argument("--port", type=int, default=7861, help="7861 by default so the live site on 7860 is undisturbed")
    ap.add_argument("--device", default=None, help="override serve.yaml device (cpu|cuda)")
    ap.add_argument("--load", action="store_true", help="load the research model before accepting requests")
    a = ap.parse_args(argv)
    STATE["config_path"] = a.config
    cfg = load_config(a.config)
    if a.device:
        cfg["device"] = a.device
    STATE["engine"] = ServingEngine(cfg)
    if a.load or os.environ.get("ONTOLOGUE_PHASE2_PRELOAD") == "1":
        STATE["engine"].load()
    print(f"[phase2] serving on http://{a.host}:{a.port} (live HiGO-R2 site untouched)", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
