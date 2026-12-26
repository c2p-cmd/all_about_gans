"""UniGen demo page, served by the KR260 itself. Start it with ./run.sh"""

import os

import numpy as np
import streamlit as st
from PIL import Image

from engine import Engine, PowerMeter

STYLES = {"quickdraw": "Doodle", "cifar10": "Photo", "mnist": "Digit", "fashion": "Clothing"}
MODEL = os.environ.get("UNIGEN_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))

st.set_page_config(page_title="UniGen on the KR260", layout="wide")


@st.cache_resource(show_spinner="Loading the network onto the DPU")
def load():
    return Engine(MODEL)


def sheet(images, columns, scale, gap=4):
    """(N, 32, 32, 3) uint8 -> one picture with a transparent gap, pixels kept square"""
    n, size = len(images), 32 * scale
    rows = -(-n // columns)
    out = Image.new("RGBA", (columns * (size + gap) - gap, rows * (size + gap) - gap), (0, 0, 0, 0))
    for i, im in enumerate(images):
        tile = Image.fromarray(im).resize((size, size), Image.NEAREST)
        out.paste(tile, ((i % columns) * (size + gap), (i // columns) * (size + gap)))
    return out


engine = load()
cfg = engine.cfg

st.title("UniGen on the KR260")
st.write("Every picture is made from random noise on this board. The neural network runs on its DPU, in 8-bit integers.")

controls, stage = st.columns([1, 2], gap="large")

with controls:
    style = st.segmented_control(
        "Style", list(STYLES), format_func=STYLES.get, default="cifar10", required=True
    )
    classes = cfg["style_classes"][style]
    first = st.selectbox("Class", classes, format_func=str.capitalize)
    second = st.selectbox(
        "Mix with",
        [None] + [c for c in classes if c != first],
        format_func=lambda c: c.capitalize() if c else "Nothing",
    )
    count = st.slider("Pictures", 1, 16, 4)
    steps = st.slider("Steps from noise to picture", 4, 40, cfg["steps"], help="Fewer steps are faster but rougher.")
    fixed = st.toggle("Repeat the same noise", help="Keep the noise and change something else to compare.")
    seed = st.number_input("Noise number", 0, 999999, 1, disabled=not fixed)
    go = st.button("Generate", type="primary", width="stretch")

with stage:
    status, picture = st.empty(), st.empty()

    if go:
        seed = int(seed) if fixed else int(np.random.default_rng().integers(1000000))
        noise = np.random.default_rng(seed).standard_normal((count, 32, 32, 3), dtype=np.float32)
        columns = min(count, 4)
        scale = {1: 12, 2: 8, 3: 6}.get(columns, 5)
        if engine.lock.locked():
            status.write("Someone else is generating. Yours starts next.")
        with engine.lock, PowerMeter() as power:
            engine.core.seconds, film = 0.0, []
            for step, x, spent in engine.sample(style, first, second, noise, steps):
                pixels = engine.to_pixels(x, style)
                film.append(pixels[0])
                status.progress(step / steps, "Step %d of %d" % (step, steps))
                picture.image(sheet(pixels, columns, scale))
            dpu = engine.core.seconds
        name = first.capitalize() + (" + " + second if second else "")
        st.session_state.last = {
            "title": "%s, %s" % (name, STYLES[style].lower()),
            "seed": seed,
            "picture": sheet(pixels, columns, scale),
            "film": sheet([film[i] for i in np.linspace(0, steps, min(steps, 9) + 1).round().astype(int)], 10, 3),
            "each": spent / count,
            "dpu": dpu / count,
            "passes": steps * engine.passes(style, bool(second)),
            "watts": power.watts,
        }

    last = st.session_state.get("last")
    if last:
        status.write("**%s** (noise number %d)" % (last["title"], last["seed"]))
        picture.image(last["picture"])
        a, b, c, d = st.columns(4)
        a.metric("Time per picture", "%.2f s" % last["each"])
        b.metric("Of that, on the DPU", "%.2f s" % last["dpu"])
        c.metric("Network passes", last["passes"], help="Per picture")
        d.metric("Board power", "%.1f W" % last["watts"] if last["watts"] else "No sensor", help="Whole board, average")
        st.caption("The first picture, from noise to finished")
        st.image(last["film"])
    else:
        status.write("Choose a style and a class, then press Generate.")
