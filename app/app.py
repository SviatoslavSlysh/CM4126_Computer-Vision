"""
Streamlit demonstrator for the CM4126 coursework: breast-ultrasound lesion classification.

Upload a breast ultrasound image -> the app shows the predicted class (benign / malignant / normal)
with temperature-calibrated probabilities and a Grad-CAM heat map.


The model file app/model.pt is exported by section 4.10 of the notebook.

Research demonstrator only - NOT a medical device.
"""
import math
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models as tvm

# Started with plain `python app/app.py` (e.g. the IDE's Run button)? Re-launch through `streamlit run`,
# because outside a Streamlit server st.stop() does nothing and the page cannot be shown.
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        import sys
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", __file__, *sys.argv[1:]]
        sys.exit(stcli.main())

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model.pt"
IMG_SIZE = 224
UNCERTAIN_BELOW = 0.6


# ---------------------------------------------------------------------------
# Model definition (mirrors build_model() in the notebook; weights come from model.pt)
# ---------------------------------------------------------------------------
def build_model(name, n_classes=3):
    """Return (model, Grad-CAM layer name, reshape mode) for the architectures used in the notebook."""
    if name in ("resnet50_sup", "resnet50_dino"):
        m = tvm.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
        return m, "layer4", None
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        return m, "features", None
    if name == "densenet121":
        m = tvm.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier.in_features, n_classes))
        return m, "features.denseblock4", None
    if name == "dinov2_vits14":
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False,
                              num_classes=n_classes, img_size=IMG_SIZE)
        return m, "blocks.11.norm1", "vit"
    raise ValueError(f"Unsupported model in checkpoint: {name}")


@st.cache_resource
def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model, cam_layer, reshape = build_model(ckpt["model_name"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()})
    return model.eval(), cam_layer, reshape, ckpt


# ---------------------------------------------------------------------------
# Pre-processing and Grad-CAM
# ---------------------------------------------------------------------------
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(gray, ckpt):
    """Same pipeline as the notebook's evaluation transform: (enhance) -> 256 -> 224, scale, 3 channels, normalise."""
    method = ckpt.get("preprocess", "none")
    if "nlm" in method:
        gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    if "clahe" in method:
        gray = _clahe.apply(gray)
    small = cv2.resize(cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA), (IMG_SIZE, IMG_SIZE),
                       interpolation=cv2.INTER_LINEAR)
    x = torch.tensor(small, dtype=torch.float32)[None] / 255.0
    x = x.expand(3, -1, -1)
    mean = torch.tensor(ckpt["mean"]).view(-1, 1, 1)
    std = torch.tensor(ckpt["std"]).view(-1, 1, 1)
    return ((x - mean) / std)[None], small


def grad_cam(model, layer_name, x, reshape=None):
    """Grad-CAM for the predicted class; returns (heat map in [0,1], logits)."""
    store = {}

    def hook(_, __, out):
        store["acts"] = out
        out.register_hook(lambda g: store.__setitem__("grads", g))

    handle = model.get_submodule(layer_name).register_forward_hook(hook)
    logits = model(x)
    model.zero_grad()
    logits[0, logits.argmax(1)].backward()
    handle.remove()
    A, G = store["acts"].detach(), store["grads"].detach()
    if reshape == "vit":
        A, G = A[:, 1:], G[:, 1:]
        s = int(math.sqrt(A.shape[1]))
        A, G = (t.reshape(1, s, s, -1).permute(0, 3, 1, 2) for t in (A, G))
    cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.numpy(), logits.detach()[0]


def overlay(gray, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.repeat(gray[:, :, None], 3, axis=2)
    return ((1 - alpha) * base + alpha * heat).astype(np.uint8)


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Breast Ultrasound Classifier", layout="wide")
st.title("Breast ultrasound lesion classification")
st.caption("CM4126 Computer Vision coursework · trained on Curated BUSI · research demonstrator, not a medical device")

if not MODEL_PATH.exists():
    st.error("app/model.pt not found - run section 4.10 of the notebook first.")
    st.stop()

model, cam_layer, reshape, ckpt = load_model()
classes = ckpt["classes"]
T = float(ckpt.get("temperature", 1.0))

with st.sidebar:
    st.header("Model")
    st.write(f"**Architecture:** `{ckpt['model_name']}`")
    st.write(f"**Preprocessing:** `{ckpt.get('preprocess', 'none')}`")
    st.write(f"**Temperature (calibration):** {T:.2f}")
    alpha = st.slider("Heat-map opacity", 0.0, 1.0, 0.45, 0.05)
    use_t = st.checkbox("Calibrated probabilities (temperature scaling)", value=True)

def find_examples():
    """Example images from a local copy of Curated BUSI (same search paths as the notebook), if present."""
    for root in [APP_DIR.parent / "data" / "Curated BUSI", APP_DIR.parent.parent / "Curated BUSI",
                 APP_DIR.parent.parent.parent / "Curated BUSI"]:
        if (root / "images").is_dir():
            return sorted((root / "images").glob("*.png"))
    return []


uploaded = st.file_uploader("Upload a breast ultrasound image (PNG/JPG)", type=["png", "jpg", "jpeg", "bmp"])
examples = find_examples()
example = None
if uploaded is None and examples:
    names = ["-"] + [p.stem for p in examples]
    choice = st.selectbox("...or pick an example from the Curated BUSI dataset", names)
    example = None if choice == "-" else examples[names.index(choice) - 1]
if uploaded is None and example is None:
    st.info("Upload an image to start (or pick an example if the Curated BUSI dataset is available locally).")
    st.stop()

gray = np.array(Image.open(uploaded if uploaded is not None else example).convert("L"))
if example is not None:
    st.caption(f"Example image `{example.name}` (ground-truth label in the file name: **{example.stem.split('_')[0]}**)")
x, small = preprocess(gray, ckpt)
cam, logits = grad_cam(model, cam_layer, x, reshape)
probs = torch.softmax(logits / (T if use_t else 1.0), 0).numpy()
pred = int(probs.argmax())

c1, c2, c3 = st.columns([1, 1, 0.8])
c1.subheader("Input")
c1.image(small, clamp=True, use_container_width=True)
c2.subheader("Grad-CAM")
c2.image(overlay(small, cam, alpha), use_container_width=True)
c3.subheader("Prediction")
colour = {"benign": "blue", "malignant": "red", "normal": "green"}[classes[pred]]
c3.markdown(f"### :{colour}[{classes[pred].upper()}]")
for c, p in zip(classes, probs):
    c3.progress(float(p), text=f"{c}: {p * 100:.1f}%")
if probs.max() < UNCERTAIN_BELOW:
    c3.warning("Low confidence - this case should be reviewed by a radiologist.")
st.caption("Grad-CAM highlights the image regions that most increased the score of the predicted class "
           "(Selvaraju et al., 2017).")
