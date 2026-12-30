"""Build docs/neural_network_map.html: the map of the Phase 10 neural network.

Same look as the PremortemAI project map (archify "classic" preset: colours,
JetBrains Mono, rounded nodes with a tinted fill, pill labels on the arrows,
legend at the bottom). Hand-written SVG, no generator needed.

Usage (from the repository root):
    uv run python docs/build_neural_network_map.py              # chosen setting
    uv run python docs/build_neural_network_map.py --reference  # plan design 64-32
Then, for the picture used in the README (needs Playwright):
    uv run --with playwright python docs/build_neural_network_map.py --png
"""

import sys
from html import escape
from pathlib import Path

import pandas as pd

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

# ---------------------------------------------------------------- facts
# Read from the grid results so the map always shows the chosen setting.
grid_path = ROOT / "report" / "neural_net_grid.csv"
if grid_path.exists() and "--reference" not in sys.argv:
    sys.path.insert(0, str(ROOT / "src"))
    from nyc_taxi_tipping.neural_net import choose_setting  # noqa: E402

    _, _, _, chosen = choose_setting(pd.read_csv(grid_path))
    LAYERS = [int(n) for n in str(chosen["hidden_layer_sizes"]).split("-")]
    ALPHA, LR = float(chosen["alpha"]), float(chosen["learning_rate_init"])
else:  # reference design of the plan
    LAYERS, ALPHA, LR = [64, 32], 1e-4, 1e-3

N_INPUTS = 57
CHOICES = ["no_tip", "btn_20", "btn_25", "btn_30", "custom"]
sizes = [N_INPUTS, *LAYERS, 5]
N_PARAMS = sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))

W, H = 2480, 1330
FONT = (DOCS / "jetbrains_mono_latin.css").read_text()

# ---------------------------------------------------------------- helpers
parts = []
add = parts.append


def node(x, y, w, h, kind, title, sub="", sub2=""):
    """A component box: tinted fill, coloured border, icon, title, subtitle."""
    add(f'<g class="node {kind}">')
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" class="box"/>')
    add(icon(x + 16, y + 14, kind))
    cy = y + h / 2 + (-6 if sub else 5) - (8 if sub2 else 0)
    add(f'<text x="{x + w / 2}" y="{cy}" class="title">{escape(title)}</text>')
    if sub:
        add(f'<text x="{x + w / 2}" y="{cy + 24}" class="sub">{escape(sub)}</text>')
    if sub2:
        add(f'<text x="{x + w / 2}" y="{cy + 44}" class="sub">{escape(sub2)}</text>')
    add("</g>")


def icon(x, y, kind):
    c = f"var(--{kind}-stroke)"
    if kind == "database":
        return (f'<g fill="none" stroke="{c}" stroke-width="1.6"><ellipse cx="{x + 6}" cy="{y + 2}" rx="6" ry="2.4"/>'
                f'<path d="M{x} {y + 2}v8c0 1.3 2.7 2.4 6 2.4s6-1.1 6-2.4v-8"/></g>')
    if kind == "security":
        return (f'<path d="M{x + 6} {y - 1}l6 2.4v4.6c0 3.6-2.6 6-6 7.2-3.4-1.2-6-3.6-6-7.2V{y + 1.4}z" '
                f'fill="none" stroke="{c}" stroke-width="1.6"/>')
    if kind == "frontend":
        return (f'<g fill="none" stroke="{c}" stroke-width="1.6"><rect x="{x}" y="{y - 1}" width="13" height="11" rx="2"/>'
                f'<path d="M{x} {y + 3}h13"/></g>')
    if kind == "external":
        return (f'<g fill="none" stroke="{c}" stroke-width="1.6"><rect x="{x + 3}" y="{y - 2}" width="10" height="9" rx="1.5"/>'
                f'<rect x="{x}" y="{y + 2}" width="10" height="9" rx="1.5"/></g>')
    return f'<text x="{x}" y="{y + 10}" class="glyph" fill="{c}">‹›</text>'


def pill(x, y, text, kind="plain"):
    w = 9.0 * len(text) + 20
    add(f'<g class="pill {kind}"><rect x="{x - w / 2}" y="{y - 13}" width="{w}" height="24" rx="12"/>'
        f'<text x="{x}" y="{y + 4}">{escape(text)}</text></g>')


def arrow(d, kind="main", label=None, at=None, dashed=False):
    cls = f"edge {kind}" + (" dashed" if dashed else "")
    add(f'<path d="{d}" class="{cls}" marker-end="url(#arrow-{kind})"/>')
    if label:
        pill(*at, label, kind)


# ---------------------------------------------------------------- canvas
add(f'<rect x="40" y="130" width="{W - 80}" height="{H - 170}" rx="28" class="card"/>')
add(f'<rect x="40" y="130" width="{W - 80}" height="{H - 170}" rx="28" fill="url(#dots)"/>')
add('<circle cx="70" cy="72" r="13" class="title-dot-halo"/><circle cx="70" cy="72" r="8" class="title-dot"/>')
add('<text x="100" y="86" class="page-title">NYC Taxi Tipping: neural network map (Phase 10)</text>')
add(f'<text x="{W - 60}" y="80" class="page-meta" text-anchor="end">feature set D · {N_INPUTS} inputs · '
    f'{" → ".join(map(str, LAYERS))} hidden · 5 outputs · {N_PARAMS:,} parameters</text>')

# ---- column 1: data and input blocks
node(90, 180, 300, 96, "database", "trips_features_activity", "200,000 trips · Sep–Oct 2024")
blocks = [
    ("Time", "12 inputs", "hour, night, rush, holiday, day"),
    ("Trip", "5 inputs", "distance, duration, speed"),
    ("Price", "3 inputs", "fare, tolls, round fare"),
    ("Vendor", "2 inputs", "payment screen company"),
    ("Neighbourhood", "35 inputs", "borough, census, activity"),
]
by = 360
for i, (t, s1, s2) in enumerate(blocks):
    node(90, by + i * 128, 300, 104, "frontend", t, s1, s2)
arrow("M240 276 V350", "plain", "split by block", (240, 318))

# ---- column 2: preprocessing
node(500, 520, 290, 140, "frontend", "Preprocessing", "build_pipeline (Phase 8)", "learned on the fold only")
for i in range(5):
    yy = by + i * 128 + 52
    add(f'<path d="M390 {yy} H440" class="edge plain"/>')
add(f'<path d="M440 {by + 52} V{by + 4 * 128 + 52}" class="edge plain"/>')
arrow("M440 590 H492", "plain")
pill(645, 494, "median + standardise · one-hot")
arrow("M790 590 H884", "main", "x: 57 numbers", (838, 562))

# ---- column 3: the network itself (node-link drawing in a lane)
lane_x, lane_y, lane_w, lane_h = 900, 200, 900, 800
add(f'<rect x="{lane_x}" y="{lane_y}" width="{lane_w}" height="{lane_h}" rx="18" class="lane"/>')
add(f'<text x="{lane_x + 24}" y="{lane_y + 38}" class="lane-title">EarlyStoppedMLP · neural_net.py</text>')
add(f'<text x="{lane_x + 24}" y="{lane_y + 62}" class="lane-sub">MLPClassifier (scikit-learn), Adam, mini-batches of 256</text>')

cols_x = [lane_x + 120, lane_x + 360, lane_x + 580, lane_x + 790]
shown = [9, 8, 6, 5] if len(LAYERS) == 2 else [9, 8, 5]
cols_x = cols_x if len(LAYERS) == 2 else [lane_x + 140, lane_x + 450, lane_x + 760]
layer_names = (["input", *[f"hidden {i + 1}" for i in range(len(LAYERS))], "output"])
layer_sub = ([f"{N_INPUTS} values", *[f"{n} neurons · ReLU" for n in LAYERS], "5 neurons · softmax"])
centre_y = 615
gap = 60
positions = []
for cx, n_show, total in zip(cols_x, shown, sizes):
    ys = [centre_y + (k - (n_show - 1) / 2) * gap for k in range(n_show)]
    positions.append((cx, ys, n_show < total))

# connections first (under the neurons)
add('<g class="synapses">')
for (x1, ys1, _), (x2, ys2, _) in zip(positions[:-1], positions[1:]):
    for a in ys1:
        for b in ys2:
            add(f'<line x1="{x1}" y1="{a}" x2="{x2}" y2="{b}"/>')
add("</g>")
for li, (cx, ys, cut) in enumerate(positions):
    kind = "in" if li == 0 else ("out" if li == len(positions) - 1 else "hid")
    for k, yy in enumerate(ys):
        if cut and k == len(ys) // 2:
            add(f'<text x="{cx}" y="{yy + 8}" class="dots-v">⋮</text>')
        else:
            add(f'<circle cx="{cx}" cy="{yy}" r="17" class="mask"/>')
            add(f'<circle cx="{cx}" cy="{yy}" r="17" class="neuron {kind}"/>')
    pill(cx, ys[0] - 62, layer_names[li], "main" if kind != "in" else "plain")
    add(f'<text x="{cx}" y="{ys[-1] + 52}" class="sub">{escape(layer_sub[li])}</text>')
# output labels
ox, oys, _ = positions[-1]
for name, yy in zip(CHOICES, oys):
    add(f'<text x="{ox + 30}" y="{yy + 5}" class="out-label">{name}</text>')
# weight labels between columns
for k, ((x1, _, _), (x2, _, _)) in enumerate(zip(positions[:-1], positions[1:]), start=1):
    add(f'<text x="{(x1 + x2) / 2}" y="{lane_y + lane_h - 40}" class="weight">W{k}, b{k}</text>')

# ---- column 4: probabilities and loss
node(1900, 520, 260, 140, "backend", "Probabilities", "p(no_tip) … p(custom)", "5 numbers, sum = 1")
arrow(f"M{lane_x + lane_w} 590 H1892", "main", "softmax", (1850, 562))
node(2220, 520, 210, 140, "backend", "Cross-entropy", "−log p(true choice)", "= log-loss")
arrow("M2160 590 H2212", "main")
node(2220, 200, 210, 110, "database", "True tip_choice", "what the passenger did")
arrow("M2385 310 V512", "plain", "label", (2385, 412))
node(1900, 300, 260, 110, "security", "L2 penalty", f"α = {ALPHA:g}", "shrinks large weights")
arrow("M2160 355 H2265 V512", "security", "+ α Σ w²", (2265, 452))

# ---- training loop (below the network)
node(2220, 760, 210, 120, "backend", "Backpropagation", "gradient of the loss", "for every weight")
arrow("M2325 660 V752", "main", "loss", (2325, 706))
node(1960, 760, 200, 120, "backend", "Adam step", f"learning rate {LR:g}", "mini-batches of 256")
arrow("M2325 880 V930 H2060 V888", "main", "gradients", (2192, 930))
arrow(f"M1960 820 H{lane_x + lane_w + 8}", "update", "update W", (1884, 790), dashed=True)

# ---- early stopping
node(1240, 1060, 560, 130, "security", "Early stopping",
     "after each epoch: log-loss on the latest 15% of trips",
     "stop after 5 epochs without gain, keep the best epoch")
arrow(f"M1520 1060 V{lane_y + lane_h + 8}", "security", "stop · restore best weights", (1640, 1030), dashed=True)

# ---- evaluation row
node(90, 1060, 300, 130, "external", "Weekly CV", "evaluate.py (Phase 8)", "1–4→5 · 1–5→6 · 1–6→7 · 1–7→8")
node(500, 1060, 290, 130, "external", "Grid · 18 settings", "size × α × learning rate", "tuned on set D")
node(900, 1060, 250, 130, "security", "One-SE rule", "simplest setting within", "1 SD of the best")
arrow("M390 1125 H492", "plain", "4 folds", (442, 1098))
arrow("M790 1125 H892", "plain", "mean ± SD", (842, 1098))
arrow(f"M1025 1060 V{lane_y + lane_h + 8}", "plain", "chosen setting", (1025, 1030))
node(1900, 1080, 260, 110, "database", "results_table.csv", "rows neural_net B and D")
node(2220, 1080, 210, 110, "database", "neural_net_D", "models/ · .joblib")
arrow("M1800 1135 H1892", "plain", "scores", (1846, 1108))
add('<text x="2325" y="1222" class="sub">→ Phase 11 (November)</text>')

# ---- legend
legend = [("frontend", "Inputs"), ("backend", "Network & training"), ("database", "Data & files"),
          ("security", "Against overfitting"), ("external", "Evaluation")]
add(f'<text x="90" y="{H - 82}" class="legend-title">Legend</text>')
lx = 90
for kind, name in legend:
    add(f'<g class="node {kind}"><rect x="{lx}" y="{H - 66}" width="26" height="18" rx="5" class="box"/></g>')
    add(f'<text x="{lx + 36}" y="{H - 52}" class="legend">{name}</text>')
    lx += 60 + 11 * len(name) + 30
add(f'<g class="pill update"><rect x="{lx}" y="{H - 68}" width="40" height="22" rx="11" stroke-dasharray="4 3"/></g>')
add(f'<text x="{lx + 50}" y="{H - 52}" class="legend">dashed = feedback to the weights</text>')

svg_body = "\n".join(p for p in parts if p)

STYLE = """
:root { --bg:#f4f5f7; --panel:#ffffff; --panel-border:#e5e7eb; --dot:#e2e7ec; --text:#111827; --muted:#5b6474;
  --lane-fill:rgba(248,250,252,.65); --lane-stroke:#cbd5e1; --arrow:#64748b; --emph:#059669;
  --frontend-fill:rgba(34,211,238,.15); --frontend-stroke:#0891b2; --backend-fill:rgba(52,211,153,.18); --backend-stroke:#059669;
  --database-fill:rgba(167,139,250,.2); --database-stroke:#7c3aed; --security-fill:rgba(251,113,133,.15); --security-stroke:#e11d48;
  --external-fill:rgba(148,163,184,.18); --external-stroke:#64748b; --synapse:rgba(100,116,139,.16); --update:#7c3aed; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#020617; --panel:#0b1222; --panel-border:#1e293b; --dot:rgba(148,163,184,.16);
  --text:#ffffff; --muted:#94a3b8; --lane-fill:rgba(15,23,42,.22); --lane-stroke:#334155; --arrow:#94a3b8; --emph:#34d399;
  --frontend-fill:rgba(8,51,68,.4); --frontend-stroke:#22d3ee; --backend-fill:rgba(6,78,59,.4); --backend-stroke:#34d399;
  --database-fill:rgba(76,29,149,.4); --database-stroke:#a78bfa; --security-fill:rgba(136,19,55,.4); --security-stroke:#fb7185;
  --external-fill:rgba(30,41,59,.5); --external-stroke:#94a3b8; --synapse:rgba(148,163,184,.14); --update:#a78bfa; } }
html, body { margin:0; background:var(--bg); }
body { font-family:'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color:var(--text); }
.wrap { max-width:100vw; overflow-x:auto; }
svg { display:block; width:100%; min-width:1100px; height:auto; }
.card { fill:var(--panel); stroke:var(--panel-border); stroke-width:1.5; }
.page-title { font-size:40px; font-weight:700; fill:var(--text); font-family:Inter, system-ui, sans-serif; }
.page-meta { font-size:17px; fill:var(--muted); }
.title-dot { fill:#7dc4e4; } .title-dot-halo { fill:rgba(125,196,228,.25); }
.box { stroke-width:2; }
.node.frontend .box { fill:var(--frontend-fill); stroke:var(--frontend-stroke); }
.node.backend .box { fill:var(--backend-fill); stroke:var(--backend-stroke); }
.node.database .box { fill:var(--database-fill); stroke:var(--database-stroke); }
.node.security .box { fill:var(--security-fill); stroke:var(--security-stroke); }
.node.external .box { fill:var(--external-fill); stroke:var(--external-stroke); }
.title { font-size:19px; font-weight:600; text-anchor:middle; fill:var(--text); }
.sub { font-size:14.5px; text-anchor:middle; fill:var(--muted); }
.glyph { font-size:13px; font-weight:700; }
.lane { fill:var(--lane-fill); stroke:var(--lane-stroke); stroke-width:1.5; stroke-dasharray:6 5; }
.lane-title { font-size:19px; font-weight:600; fill:var(--text); }
.lane-sub { font-size:14.5px; fill:var(--muted); }
.edge { fill:none; stroke-width:2.2; }
.edge.main { stroke:var(--emph); } .edge.plain { stroke:var(--arrow); stroke-width:1.8; }
.edge.security { stroke:var(--security-stroke); } .edge.update { stroke:var(--update); }
.edge.dashed { stroke-dasharray:7 6; }
.pill rect { fill:var(--panel); stroke:var(--lane-stroke); stroke-width:1.2; }
.pill text { font-size:13.5px; text-anchor:middle; fill:var(--muted); }
.pill.main text { fill:var(--emph); } .pill.security text { fill:var(--security-stroke); } .pill.update text { fill:var(--update); }
.pill.update rect { stroke:var(--update); }
.synapses line { stroke:var(--synapse); stroke-width:1; }
.mask { fill:var(--panel); }
.neuron { stroke-width:2; }
.neuron.in { fill:var(--frontend-fill); stroke:var(--frontend-stroke); }
.neuron.hid { fill:var(--backend-fill); stroke:var(--backend-stroke); }
.neuron.out { fill:var(--backend-fill); stroke:var(--emph); stroke-width:2.6; }
.dots-v { font-size:28px; text-anchor:middle; fill:var(--muted); }
.out-label { font-size:15px; fill:var(--text); }
.weight { font-size:15px; text-anchor:middle; fill:var(--muted); font-style:italic; }
.legend-title { font-size:20px; font-weight:600; fill:var(--text); font-family:Inter, system-ui, sans-serif; }
.legend { font-size:15px; fill:var(--muted); }
"""

markers = "".join(
    f'<marker id="arrow-{k}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'
    for k, c in [("main", "var(--emph)"), ("plain", "var(--arrow)"), ("security", "var(--security-stroke)"), ("update", "var(--update)")]
)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Neural network map</title>
<style>
{FONT}
{STYLE}
</style>
</head>
<body>
<div class="wrap">
<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Map of the Phase 10 neural network: inputs, preprocessing, two hidden layers, softmax output, loss, backpropagation, early stopping and evaluation">
<defs>{markers}
<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.4" fill="var(--dot)"/></pattern>
</defs>
{svg_body}
</svg>
</div>
</body>
</html>
"""

out = DOCS / "neural_network_map.html"
out.write_text(html, encoding="utf-8")
print("written", out)

if "--png" in sys.argv:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1,
                                color_scheme="light")
        page.goto(out.as_uri())
        page.wait_for_timeout(400)
        page.locator("svg").screenshot(path=str(DOCS / "neural_network_map.png"))
        browser.close()
    print("written", DOCS / "neural_network_map.png")
