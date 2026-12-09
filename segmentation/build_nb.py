#!/usr/bin/env python3
"""Builds image_segmentation_voc.ipynb (semantic + instance segmentation on Pascal VOC 2012)."""
import nbformat as nbf
from pathlib import Path

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ----------------------------------------------------------------------------------------------
md(r"""
# Image Segmentation: Semantic and Instance Segmentation on Pascal VOC 2012

**Name:** Bilal Ahmad  **Reg. No.:** 2023162

**Goal:** explore different architectures for **semantic** segmentation (one class label per pixel) and **instance** segmentation (a separate mask for every object). Train them on the same data, compare them with the same metrics, and then build the best model for each problem.

| # | Section | What happens |
|---|---|---|
| 1 | Setup | libraries, GPU check, reproducibility |
| 2 | Data | Pascal VOC 2012 audit, class/instance statistics, train / hold-out / val split |
| 3 | Instance data conversion | VOC `SegmentationObject` masks to COCO (Mask R-CNN, evaluation) and YOLO polygon format; YOLO training starts in the background on the 2nd GPU |
| 4 | Semantic: architecture exploration | U-Net, FPN, PSPNet, DeepLabV3, DeepLabV3+ (ResNet-50) and SegFormer-B2, trained with the same recipe |
| 5 | Semantic: comparison | mIoU, pixel accuracy, per-class IoU, parameters, GFLOPs, FPS, learning curves |
| 6 | Semantic: best model | longer schedule for the winner, multi-scale + flip test-time augmentation, confusion matrix, qualitative results, failure cases |
| 7 | Instance: Mask R-CNN | ResNet-50-FPN v2, fine-tuned from COCO |
| 8 | Instance: YOLOv11-seg | single-stage real-time model, fine-tuned from COCO |
| 9 | Instance: comparison | COCO mask/box AP with the **same** pycocotools evaluator on VOC val, per-class AP, speed, qualitative results |
| 10 | Semantic vs instance | side-by-side outputs of both best models on the same images |
| 11 | Summary | final numbers, saved weights |

**Protocol.** The official VOC `train` split (1,464 images) is divided into *train* (90 %) and *hold-out* (10 %). The hold-out set is used for model selection and learning curves. The official VOC `val` split (1,449 images) is never used for training or selection, so it acts as the test set. (VOC test labels are not public.)

> Run on **Kaggle**, with GPU T4 x2, Internet on, and the dataset `huanghanchina/pascal-voc-2012` attached. Set `SEG_SMOKE=1` for a short debug run.
""")

md(r"""
## 0. Architecture exploration (literature review)

### Semantic segmentation: assign one of K classes to every pixel
| Architecture | Key idea | Strengths | Weaknesses |
|---|---|---|---|
| **FCN** (Long et al., 2015) | replace the FC layers of a classifier with convolutions, upsample with skip connections | first end-to-end model; simple | coarse output (stride 8 to 32), weak boundaries |
| **U-Net** (Ronneberger et al., 2015) | symmetric encoder-decoder with skip connections at every scale | sharp boundaries, works with little data (medical) | small receptive field and no global context module |
| **SegNet** (2015) | decoder upsamples with pooling indices | memory efficient | lower accuracy than U-Net / DeepLab |
| **PSPNet** (Zhao et al., 2017) | pyramid pooling module (1, 2, 3, 6 bins) adds global context | good at scene-level context | coarse (1/8) output, blurry edges |
| **DeepLabV3** (Chen et al., 2017) | dilated (atrous) ResNet + ASPP (multi-rate atrous conv + image pooling) | large receptive field without losing resolution | output stride 8 is heavy; no low-level decoder |
| **DeepLabV3+** (Chen et al., 2018) | DeepLabV3 encoder + light decoder that fuses 1/4-scale low-level features | context **and** sharp boundaries; strong VOC baseline | more computation than U-Net |
| **FPN** (Kirillov et al., 2019, panoptic FPN) | top-down feature pyramid, all levels merged at 1/4 scale | efficient multi-scale fusion | less global context than ASPP/PPM |
| **HRNet** (2019) | keeps high-resolution branches through the whole network | very precise boundaries | heavy, slow to train |
| **SegFormer** (Xie et al., 2021) | hierarchical Mix-Transformer encoder + all-MLP decoder | global self-attention, robust, efficient | needs more data/epochs; attention cost grows with resolution |
| **Mask2Former** (2022) | mask classification with masked-attention transformer decoder; one model for semantic/instance/panoptic | state-of-the-art | very expensive to train on a free GPU |

### Instance segmentation: detect each object and give it its own mask
| Architecture | Family | Key idea | Strengths | Weaknesses |
|---|---|---|---|---|
| **Mask R-CNN** (He et al., 2017) | two-stage, top-down | Faster R-CNN + RoIAlign + small FCN mask head per box | accurate, well understood, strong on overlapping objects | slow, 28x28 masks lose detail |
| **YOLACT** (2019) | single-stage | prototype masks + per-instance coefficients | real-time | lower mask quality |
| **SOLOv2** (2020) | box-free | predicts masks by location ("segment objects by locations") with dynamic kernels | no boxes, good masks | complex post-processing |
| **CondInst** (2020) | single-stage | dynamic per-instance mask head | high-resolution masks | less tooling |
| **YOLOv8/11-seg** (Ultralytics) | single-stage, anchor-free | YOLO detector + prototype mask branch (YOLACT-style) | very fast, easy to deploy | weaker on small/occluded objects |
| **Mask2Former** (2022) | query-based transformer | set prediction of masks | state-of-the-art accuracy | heavy |
| **SAM** (2023) | promptable foundation model | segments anything given points/boxes | zero-shot masks | no class labels by itself; needs a detector |

**What this notebook trains.** For semantic segmentation, six architectures that cover the main design families: a skip-connection decoder (U-Net), a feature pyramid (FPN), pyramid pooling (PSPNet), atrous/ASPP (DeepLabV3), atrous + decoder (DeepLabV3+) and a transformer (SegFormer). The CNN models share the same ImageNet ResNet-50 encoder, so the comparison isolates the *decoder design*. For instance segmentation, the two main paradigms: two-stage **Mask R-CNN** and single-stage real-time **YOLOv11-seg**. Mask2Former and HRNet are left out on purpose, because they do not fit the training budget of a free GPU.
""")

# ----------------------------------------------------------------------------------------------
md("## 1. Setup")
code(r"""
import os, sys, subprocess, json, time, random, math, glob, shutil, warnings, gc
warnings.filterwarnings("ignore")
os.environ["WANDB_MODE"] = "disabled"; os.environ["COMET_MODE"] = "disabled"
SMOKE   = os.environ.get("SEG_SMOKE", "0") == "1"     # tiny debug run
OFFLINE = os.environ.get("SEG_OFFLINE", "0") == "1"   # no pretrained-weight downloads (local CPU test only)

def pip(*pk):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pk], check=False)
try:
    import segmentation_models_pytorch as smp
except ImportError:
    pip("segmentation-models-pytorch>=0.4"); import segmentation_models_pytorch as smp
try:
    import ultralytics
except ImportError:
    pip("ultralytics>=8.3"); import ultralytics
try:
    import pycocotools
except ImportError:
    pip("pycocotools"); import pycocotools

import numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
import matplotlib; import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
from tqdm.auto import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
from IPython.display import display

def seed_all(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all(42)
cv2.setNumThreads(0)

NGPU   = torch.cuda.device_count()
DEVICE = torch.device("cuda:0" if NGPU else "cpu")
if not NGPU and not SMOKE:
    raise SystemExit("No GPU found. On Kaggle: Settings > Accelerator > GPU T4 x2.")
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./seg_work").resolve()
OUT  = WORK / "outputs"; FIG = OUT / "figures"
for p in (OUT, FIG, OUT / "weights"): p.mkdir(parents=True, exist_ok=True)
NUM_WORKERS = min(4, os.cpu_count() or 2)
T0 = time.time()

try:
    get_ipython().run_line_magic("config", "InlineBackend.figure_formats = ['jpeg']")   # keep the .ipynb small
    plt.rcParams["savefig.jpeg_quality"] = 80
except Exception: pass
def savefig(name):
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight"); plt.show()

print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | torchvision {torchvision.__version__} | "
      f"smp {smp.__version__} | ultralytics {ultralytics.__version__}")
for i in range(NGPU):
    p = torch.cuda.get_device_properties(i); print(f"GPU{i}: {p.name}, {p.total_memory/2**30:.1f} GB")
print("SMOKE =", SMOKE, "| OFFLINE =", OFFLINE, "| workers =", NUM_WORKERS, "| outputs ->", OUT)
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 2. Data: Pascal VOC 2012

VOC 2012 has **20 object classes plus background**. Each image in the segmentation subset comes with two PNG annotations:
* `SegmentationClass`: pixel value = class id (0 = background, 1-20 = objects, **255 = "void" boundary/difficult pixels**, which are ignored in the loss and in the metrics);
* `SegmentationObject`: pixel value = instance id. Combining it with the class PNG gives one mask per object, which is what instance segmentation needs.
""")
code(r"""
VOC_CLASSES = ["background","aeroplane","bicycle","bird","boat","bottle","bus","car","cat","chair","cow",
               "diningtable","dog","horse","motorbike","person","pottedplant","sheep","sofa","train","tvmonitor"]
NC = len(VOC_CLASSES); IGNORE = 255

def voc_palette(n=256):
    pal = np.zeros((n, 3), np.uint8)
    for i in range(n):
        c, r, g, b = i, 0, 0, 0
        for j in range(8):
            r |= ((c >> 0) & 1) << (7 - j); g |= ((c >> 1) & 1) << (7 - j); b |= ((c >> 2) & 1) << (7 - j); c >>= 3
        pal[i] = (r, g, b)
    return pal
PALETTE = voc_palette(); PALETTE[255] = (255, 255, 255)

def find_voc():
    cands = []
    if os.environ.get("VOC_ROOT"): cands.append(Path(os.environ["VOC_ROOT"]))
    for base in (Path("/kaggle/input"), WORK / "voc_dl"):
        if base.exists():
            cands += [p.parent for p in base.rglob("SegmentationObject") if p.is_dir()]
    for c in cands:
        if (c / "JPEGImages").exists() and (c / "ImageSets" / "Segmentation" / "train.txt").exists():
            return c
    import kagglehub                       # Colab / local fallback (needs Kaggle credentials)
    p = Path(kagglehub.dataset_download("huanghanchina/pascal-voc-2012"))
    return next(q.parent for q in p.rglob("SegmentationObject") if q.is_dir())

VOC = find_voc(); print("VOC root:", VOC)
read_ids = lambda s: (VOC / "ImageSets" / "Segmentation" / f"{s}.txt").read_text().split()
official_train, official_val = read_ids("train"), read_ids("val")
rng = random.Random(0); shuffled = official_train[:]; rng.shuffle(shuffled)
n_hold = max(2, int(0.10 * len(shuffled)))
SPLITS = {"train": sorted(shuffled[n_hold:]), "holdout": sorted(shuffled[:n_hold]), "val": official_val}
if SMOKE:
    SPLITS = {k: v[: {"train": 24, "holdout": 6, "val": 8}[k]] for k, v in SPLITS.items()}
print({k: len(v) for k, v in SPLITS.items()})

img_path = lambda i: VOC / "JPEGImages" / f"{i}.jpg"
cls_path = lambda i: VOC / "SegmentationClass" / f"{i}.png"
obj_path = lambda i: VOC / "SegmentationObject" / f"{i}.png"
load_rgb = lambda i: cv2.cvtColor(cv2.imread(str(img_path(i))), cv2.COLOR_BGR2RGB)
load_cls = lambda i: np.array(Image.open(cls_path(i)))
load_obj = lambda i: np.array(Image.open(obj_path(i)))

def instances_of(i):
    "list of (class_id, binary mask) for one image"
    cm, om = load_cls(i), load_obj(i); out = []
    for k in np.unique(om):
        if k in (0, 255): continue
        m = om == k; c = cm[m]; c = c[(c > 0) & (c < 255)]
        if c.size == 0: continue
        out.append((int(np.bincount(c).argmax()), m))
    return out
""")

md("### 2.1 Dataset audit and statistics")
code(r"""
rows = []
for split, ids in SPLITS.items():
    for i in tqdm(ids, desc=split, leave=False):
        cm = load_cls(i); inst = instances_of(i)
        rows.append(dict(split=split, id=i, h=cm.shape[0], w=cm.shape[1], void_frac=(cm == 255).mean(),
                         n_inst=len(inst), **{f"px_{c}": int((cm == k).sum()) for k, c in enumerate(VOC_CLASSES)},
                         **{f"in_{c}": sum(1 for cl, _ in inst if cl == k) for k, c in enumerate(VOC_CLASSES) if k}))
audit = pd.DataFrame(rows); audit.to_csv(OUT / "dataset_audit.csv", index=False)
summary = audit.groupby("split").agg(images=("id", "count"), mean_h=("h", "mean"), mean_w=("w", "mean"),
                                     instances=("n_inst", "sum"), inst_per_img=("n_inst", "mean"),
                                     void_pct=("void_frac", lambda x: 100 * x.mean())).round(2)
missing = [i for ids in SPLITS.values() for i in ids if not img_path(i).exists() or not cls_path(i).exists()]
print("missing files:", len(missing)); display(summary)

tr = audit[audit.split == "train"]
px = np.array([tr[f"px_{c}"].sum() for c in VOC_CLASSES], float); px /= px.sum()
ins = np.array([tr[f"in_{c}"].sum() for c in VOC_CLASSES[1:]])
fig, ax = plt.subplots(1, 3, figsize=(18, 4.2))
ax[0].bar(VOC_CLASSES, 100 * px, color=PALETTE[:NC] / 255, edgecolor="k"); ax[0].set_yscale("log")
ax[0].set_title("Pixel share per class (train, log scale)"); ax[0].set_ylabel("% of labelled pixels")
ax[1].bar(VOC_CLASSES[1:], ins, color=PALETTE[1:NC] / 255, edgecolor="k"); ax[1].set_title("Object instances per class (train)")
ax[2].hist(tr.n_inst, bins=range(0, tr.n_inst.max() + 2), color="#4c72b0", edgecolor="k"); ax[2].set_title("Instances per image (train)")
ax[2].set_xlabel("# instances")
for a in ax[:2]: a.tick_params(axis="x", rotation=75)
plt.tight_layout(); savefig("01_dataset_stats")
print(f"background = {100*px[0]:.1f}% of pixels; rarest object class = {VOC_CLASSES[1+px[1:].argmin()]} ({100*px[1:].min():.2f}%)")
""")

code(r"""
def colorize(m): return PALETTE[m]
def inst_colorize(om):
    rng_ = np.random.RandomState(3); col = rng_.randint(40, 255, (256, 3)).astype(np.uint8); col[0] = 0; col[255] = 255
    return col[om]
ex = SPLITS["train"][:5]
fig, ax = plt.subplots(3, len(ex), figsize=(3.6 * len(ex), 8.5))
for j, i in enumerate(ex):
    ax[0, j].imshow(load_rgb(i)); ax[0, j].set_title(i, fontsize=9)
    ax[1, j].imshow(colorize(load_cls(i))); ax[2, j].imshow(inst_colorize(load_obj(i)))
for a, t in zip(ax[:, 0], ["image", "semantic GT\n(SegmentationClass)", "instance GT\n(SegmentationObject)"]): a.set_ylabel(t)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); savefig("02_samples")
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 3. Instance data conversion (COCO and YOLO formats)

* **COCO JSON** (run-length-encoded masks) for every split. Mask R-CNN reads it, and **pycocotools evaluates both instance models with the same code**.
* **YOLO-seg labels**: each instance mask becomes a normalised polygon (`cv2.findContours`). An instance split into several parts (for example a person behind a chair) is stored as one polygon, with the parts joined by zero-width bridges, as Ultralytics does.

Because the two GPUs would otherwise wait on each other, **YOLOv11-seg training starts right away as a background process on GPU 1**, while the semantic models and Mask R-CNN use GPU 0. Results are collected in Section 8.
""")
code(r"""
CATS = [{"id": k, "name": c} for k, c in enumerate(VOC_CLASSES) if k]
def build_coco(ids):
    images, anns, aid = [], [], 1
    for n, i in enumerate(ids, 1):
        h, w = load_cls(i).shape; images.append({"id": n, "file_name": f"{i}.jpg", "height": h, "width": w})
        for c, m in instances_of(i):
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8))); area = float(mask_utils.area(rle))
            rle["counts"] = rle["counts"].decode()
            anns.append({"id": aid, "image_id": n, "category_id": c, "segmentation": rle, "area": area,
                         "bbox": [float(x) for x in mask_utils.toBbox(rle)], "iscrowd": 0}); aid += 1
    return {"images": images, "annotations": anns, "categories": CATS}
COCO_DIR = WORK / "coco"; COCO_DIR.mkdir(exist_ok=True)
for s, ids in SPLITS.items():
    json.dump(build_coco(ids), open(COCO_DIR / f"{s}.json", "w"))
print({s: len(json.load(open(COCO_DIR / f"{s}.json"))["annotations"]) for s in SPLITS}, "instances")

def mask_to_polygon(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c.reshape(-1, 2) for c in cs if len(c) >= 3]
    if not cs: return None
    cs.sort(key=lambda c: -cv2.contourArea(c))
    poly = cs[0]
    for c in cs[1:]:                                   # bridge extra parts into the main polygon
        if cv2.contourArea(c) < 20: continue
        d = ((poly[:, None, :] - c[None, :, :]) ** 2).sum(-1); a, b = np.unravel_index(d.argmin(), d.shape)
        poly = np.concatenate([poly[:a + 1], np.roll(c, -b, 0), c[b:b + 1], poly[a:]])
    return poly

YOLO_DIR = WORK / "yolo_voc"
for s in ("train", "holdout"):
    (YOLO_DIR / "images" / s).mkdir(parents=True, exist_ok=True); (YOLO_DIR / "labels" / s).mkdir(parents=True, exist_ok=True)
    for i in tqdm(SPLITS[s], desc=f"yolo {s}", leave=False):
        dst = YOLO_DIR / "images" / s / f"{i}.jpg"
        if not dst.exists(): os.symlink(img_path(i), dst)
        h, w = load_cls(i).shape; lines = []
        for c, m in instances_of(i):
            p = mask_to_polygon(m)
            if p is None: continue
            lines.append(" ".join([str(c - 1)] + [f"{x / w:.5f} {y / h:.5f}" for x, y in p]))
        (YOLO_DIR / "labels" / s / f"{i}.txt").write_text("\n".join(lines))
(YOLO_DIR / "voc_seg.yaml").write_text(
    f"path: {YOLO_DIR}\ntrain: images/train\nval: images/holdout\nnames:\n" +
    "".join(f"  {k - 1}: {c}\n" for k, c in enumerate(VOC_CLASSES) if k))

# visual check of the conversion
i = SPLITS["train"][1]; im = load_rgb(i).copy(); h, w = im.shape[:2]
for ln in (YOLO_DIR / "labels" / "train" / f"{i}.txt").read_text().splitlines():
    v = ln.split(); pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
    cv2.polylines(im, [pts], True, (255, 255, 0), 2); cv2.putText(im, VOC_CLASSES[int(v[0]) + 1], tuple(pts[0]), 0, .6, (255, 255, 0), 2)
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ax[0].imshow(inst_colorize(load_obj(i))); ax[0].set_title("instance PNG")
ax[1].imshow(im); ax[1].set_title("converted YOLO polygons"); [a.axis("off") for a in ax]; savefig("03_yolo_conversion")
""")

code(r"""
YOLO_MODEL  = "yolo11m-seg.yaml" if OFFLINE else "yolo11m-seg.pt"
YOLO_EPOCHS = 1 if SMOKE else 60
yolo_script = WORK / "train_yolo.py"
yolo_script.write_text(f'''
from ultralytics import YOLO
m = YOLO("{YOLO_MODEL}")
m.train(data="{YOLO_DIR / 'voc_seg.yaml'}", epochs={YOLO_EPOCHS}, imgsz={320 if SMOKE else 640}, batch={4 if SMOKE else 16},
        device="{'0' if NGPU else 'cpu'}", workers=2, cache="ram", project="{WORK / 'yolo_runs'}", name="voc", exist_ok=True,
        patience=100, cos_lr=True, close_mosaic=10, seed=0, plots=True, verbose=False)
''')
YOLO_LOG = WORK / "yolo_train.log"
yolo_proc = None
if NGPU >= 2:     # train on GPU 1 in the background, in parallel with GPU 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
    yolo_proc = subprocess.Popen([sys.executable, str(yolo_script)], stdout=open(YOLO_LOG, "w"), stderr=subprocess.STDOUT, env=env)
    print("YOLOv11-seg training started in the background on GPU 1, pid", yolo_proc.pid)
else:
    print("Only one GPU: YOLOv11-seg will be trained in Section 8.")
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 4. Semantic segmentation: architecture exploration

**Shared training recipe** (identical for every architecture, so differences come from the architecture alone):
* input: random scale 0.5-2.0, random 384x384 crop (padded with *ignore*), horizontal flip, colour jitter, ImageNet normalisation;
* loss: cross-entropy + 0.5 x Dice (the Dice term counters the heavy background imbalance seen in Section 2), void pixels ignored;
* AdamW, encoder learning rate 1e-4 / decoder 1e-3, weight decay 1e-4, 1-epoch warm-up then cosine decay, mixed precision (fp16), batch 12;
* evaluation at full image resolution (padded to a multiple of 32) with a confusion matrix, giving **mIoU**, pixel accuracy and mean class accuracy.
""")
code(r"""
MEAN, STD = np.array([0.485, 0.456, 0.406]) * 255, np.array([0.229, 0.224, 0.225]) * 255
CROP = 160 if SMOKE else 384

class VOCSemantic(torch.utils.data.Dataset):
    def __init__(self, ids, train): self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]; im = load_rgb(i).astype(np.float32); m = load_cls(i)
        if self.train:
            s = random.uniform(0.5, 2.0); h, w = m.shape; nh, nw = int(h * s + .5), int(w * s + .5)
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR); m = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
            ph, pw = max(CROP - nh, 0), max(CROP - nw, 0)
            if ph or pw:
                im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=MEAN.tolist())
                m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
            y, x = random.randint(0, m.shape[0] - CROP), random.randint(0, m.shape[1] - CROP)
            im, m = im[y:y + CROP, x:x + CROP], m[y:y + CROP, x:x + CROP]
            if random.random() < 0.5: im, m = im[:, ::-1], m[:, ::-1]
            im = im * random.uniform(0.75, 1.25) + random.uniform(-20, 20)       # brightness / contrast jitter
            im = np.clip(im, 0, 255)
        else:                                                                    # pad to multiple of 32, pad = ignore
            h, w = m.shape; ph, pw = (-h) % 32, (-w) % 32
            im = cv2.copyMakeBorder(im, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=MEAN.tolist())
            m = cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        im = (im - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float(), torch.from_numpy(np.ascontiguousarray(m)).long()

def loader(ids, train, bs=12):
    return torch.utils.data.DataLoader(VOCSemantic(ids, train), batch_size=bs if train else 1, shuffle=train, drop_last=train,
                                       num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=train and NUM_WORKERS > 0)

def conf_matrix(pred, gt):
    k = gt != IGNORE
    return torch.bincount(gt[k] * NC + pred[k], minlength=NC * NC).reshape(NC, NC)

def seg_metrics(cm):
    cm = cm.double(); tp = cm.diag(); iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
    present = cm.sum(1) > 0
    return dict(mIoU=float(iou[present].mean()), pixel_acc=float(tp.sum() / cm.sum()),
                mean_acc=float((tp / cm.sum(1).clamp(min=1))[present].mean()), iou=iou.cpu().numpy())

@torch.no_grad()
def predict_logits(model, x, scales=(1.0,), flip=False):
    H, W = x.shape[-2:]; acc = 0
    for s in scales:
        xs = x if s == 1 else F.interpolate(x, size=(int(H * s / 32 + .5) * 32, int(W * s / 32 + .5) * 32), mode="bilinear", align_corners=False)
        for fl in ([False, True] if flip else [False]):
            xi = xs.flip(-1) if fl else xs
            with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                o = model(xi).float()
            if fl: o = o.flip(-1)
            acc = acc + F.interpolate(o, size=(H, W), mode="bilinear", align_corners=False).softmax(1)
    return acc

@torch.no_grad()
def evaluate_sem(model, ids, scales=(1.0,), flip=False, keep_per_image=False):
    model.eval(); cm = torch.zeros(NC, NC, dtype=torch.long, device=DEVICE); per = []
    for x, y in loader(ids, False):
        x, y = x.to(DEVICE), y.to(DEVICE); p = predict_logits(model, x, scales, flip).argmax(1)
        c = conf_matrix(p.flatten(), y.flatten()); cm += c
        if keep_per_image: per.append(seg_metrics(c)["mIoU"])
    r = seg_metrics(cm); r["cm"] = cm.cpu().numpy()
    if keep_per_image: r["per_image"] = per
    return r
""")

code(r"""
ENC_W = None if OFFLINE else "imagenet"
SEM_ARCHS = {   # name: (smp architecture, encoder)
    "U-Net":      ("Unet",          "resnet50"),
    "FPN":        ("FPN",           "resnet50"),
    "PSPNet":     ("PSPNet",        "resnet50"),
    "DeepLabV3":  ("DeepLabV3",     "resnet50"),
    "DeepLabV3+": ("DeepLabV3Plus", "resnet50"),
    "SegFormer":  ("Segformer",     "mit_b0" if SMOKE else "mit_b2"),
}
def make_sem(name):
    arch, enc = SEM_ARCHS[name]
    kw = {"upsampling": 8} if arch == "PSPNet" else {}
    return smp.create_model(arch, encoder_name=enc, encoder_weights=ENC_W, classes=NC, **kw)

dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
def sem_loss(out, y): return F.cross_entropy(out, y, ignore_index=IGNORE) + 0.5 * dice(out, y)

def train_sem(name, epochs, tag=None, eval_every=1):
    tag = tag or name; seed_all(42); model = make_sem(name).to(DEVICE)
    enc_p = list(model.encoder.parameters()); enc_ids = {id(p) for p in enc_p}
    opt = torch.optim.AdamW([{"params": enc_p, "lr": 1e-4},
                             {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": 1e-3}], weight_decay=1e-4)
    dl = loader(SPLITS["train"], True); total = epochs * len(dl); warm = len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    hist, best, t0 = [], -1, time.time()
    for ep in range(1, epochs + 1):
        model.train(); tl = 0
        for x, y in tqdm(dl, desc=f"{tag} ep{ep}", leave=False):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = sem_loss(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        row = {"model": tag, "epoch": ep, "train_loss": tl / len(dl)}
        if ep % eval_every == 0 or ep == epochs:
            r = evaluate_sem(model, SPLITS["holdout"]); row.update(holdout_mIoU=r["mIoU"], holdout_pixacc=r["pixel_acc"])
            if r["mIoU"] > best: best = r["mIoU"]; torch.save(model.state_dict(), OUT / "weights" / f"sem_{tag}.pth")
        hist.append(row)
        print(f"{tag:12s} ep {ep:2d}/{epochs}  loss {row['train_loss']:.4f}  hold-out mIoU {row.get('holdout_mIoU', float('nan')):.4f}  [{(time.time()-t0)/60:.1f} min]")
    model.load_state_dict(torch.load(OUT / "weights" / f"sem_{tag}.pth", map_location=DEVICE))
    return model, pd.DataFrame(hist), time.time() - t0
""")

code(r"""
def count_params(m): return sum(p.numel() for p in m.parameters()) / 1e6

def gflops(model, size=512):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval(); x = torch.randn(1, 3, size, size, device=next(model.parameters()).device)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc: model(x)
        return fc.get_total_flops() / 2e9      # multiply-accumulates, the usual "GFLOPs" convention
    except Exception as e:
        print("flop count failed:", e); return float("nan")

@torch.no_grad()
def fps(model, size=512, n=50):
    model.eval(); x = torch.randn(1, 3, size, size, device=DEVICE)
    if DEVICE.type != "cuda": n = 3
    for _ in range(5 if DEVICE.type == "cuda" else 1):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"): model(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"): model(x)
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    return n / (time.time() - t)

EPOCHS_CMP = 1 if SMOKE else 20
sem_results, sem_hist = {}, []
for name in SEM_ARCHS:
    model, h, secs = train_sem(name, EPOCHS_CMP)
    r = evaluate_sem(model, SPLITS["val"])
    sem_results[name] = dict(mIoU=r["mIoU"], pixel_acc=r["pixel_acc"], mean_acc=r["mean_acc"], iou=r["iou"],
                             holdout_mIoU=h.holdout_mIoU.max(), params_M=count_params(model), GFLOPs=gflops(model),
                             FPS=fps(model), train_min=secs / 60)
    sem_hist.append(h); print(f"==> {name}: VOC val mIoU = {r['mIoU']:.4f}\n")
    del model; gc.collect(); torch.cuda.empty_cache()
sem_hist = pd.concat(sem_hist); sem_hist.to_csv(OUT / "semantic_training_history.csv", index=False)
""")

# ----------------------------------------------------------------------------------------------
md("## 5. Semantic segmentation: comparison")
code(r"""
cmp = pd.DataFrame({k: {c: v[c] for c in ["mIoU", "pixel_acc", "mean_acc", "holdout_mIoU", "params_M", "GFLOPs", "FPS", "train_min"]}
                    for k, v in sem_results.items()}).T
cmp[["mIoU", "pixel_acc", "mean_acc", "holdout_mIoU"]] *= 100
cmp = cmp.sort_values("holdout_mIoU", ascending=False).round(2)
cmp.index.name = "architecture"; cmp.to_csv(OUT / "semantic_comparison.csv")
print(f"All models: {EPOCHS_CMP} epochs, same recipe. mIoU / accuracies in %, VOC val (1,449 images, never used for selection).")
display(cmp)

MCOL = {n: f"C{k}" for k, n in enumerate(SEM_ARCHS)}          # one fixed colour per architecture
fig, ax = plt.subplots(1, 3, figsize=(19, 4.6))
for n, g in sem_hist.groupby("model", sort=False):
    ax[0].plot(g.epoch, g.train_loss, marker=".", label=n, c=MCOL[n]); ax[1].plot(g.epoch, 100 * g.holdout_mIoU, marker=".", label=n, c=MCOL[n])
ax[0].set_title("Training loss"); ax[1].set_title("Hold-out mIoU (%)"); [a.set_xlabel("epoch") for a in ax[:2]]; ax[0].legend()
for n, r in cmp.iterrows():
    ax[2].scatter(r.FPS, r.mIoU, s=30 + 6 * r.params_M, c=MCOL[n]); ax[2].annotate(f"{n}\n{r.params_M:.0f}M, {r.GFLOPs:.0f} GFLOPs", (r.FPS, r.mIoU), fontsize=8)
ax[2].set_xlabel("FPS (512x512, T4, fp16)"); ax[2].set_ylabel("VOC val mIoU (%)"); ax[2].set_title("Accuracy vs speed (bubble = params)")
plt.tight_layout(); savefig("04_semantic_curves_tradeoff")

iou_tab = pd.DataFrame({k: 100 * v["iou"] for k, v in sem_results.items()}, index=VOC_CLASSES)[cmp.index]
iou_tab.round(1).to_csv(OUT / "semantic_per_class_iou.csv")
plt.figure(figsize=(18, 4.6)); iou_tab.plot.bar(ax=plt.gca(), width=0.85, color=[MCOL[n] for n in iou_tab.columns]); plt.ylabel("IoU (%)")
plt.title("Per-class IoU on VOC val, all architectures"); plt.xticks(rotation=60); plt.legend(ncol=6); savefig("05_semantic_per_class")
""")

code(r"""
# same images, every architecture
vis_ids = SPLITS["val"][3:8] if not SMOKE else SPLITS["val"][:3]
models_cache = {}
def load_sem(tag, name=None):
    m = make_sem(name or tag).to(DEVICE); m.load_state_dict(torch.load(OUT / "weights" / f"sem_{tag}.pth", map_location=DEVICE)); return m.eval()
def sem_pred(model, i, scales=(1.0,), flip=False):
    x, _ = VOCSemantic([i], False)[0]; h, w = load_cls(i).shape
    return predict_logits(model, x[None].to(DEVICE), scales, flip).argmax(1)[0, :h, :w].cpu().numpy()
names = list(cmp.index)
fig, ax = plt.subplots(len(vis_ids), len(names) + 2, figsize=(2.6 * (len(names) + 2), 2.3 * len(vis_ids)))
preds = {n: [sem_pred(m := load_sem(n), i) for i in vis_ids] for n in names}
for r, i in enumerate(vis_ids):
    ax[r, 0].imshow(load_rgb(i)); ax[r, 1].imshow(colorize(load_cls(i)))
    for c, n in enumerate(names): ax[r, c + 2].imshow(colorize(preds[n][r]))
for c, t in enumerate(["image", "ground truth"] + names): ax[0, c].set_title(t, fontsize=10)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); savefig("06_semantic_qualitative_all")
""")

md(r"""
**How to read the comparison** (filled in from the numbers above in the report):
* The **decoder design** is the only thing that changes between the five ResNet-50 CNNs.
* Models without a high-resolution path (PSPNet, DeepLabV3) tend to give blobby masks, while skip/decoder models (U-Net, FPN, DeepLabV3+) keep thin structures such as bicycle frames and chair legs.
* Context modules (ASPP, PPM, self-attention) help on large, ambiguous regions (sofa vs chair, cow vs horse vs sheep).
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 6. Semantic segmentation: best model

The architecture with the **highest hold-out mIoU** is selected (VOC val is not used for this choice) and trained again with a longer schedule. It is then evaluated with **test-time augmentation** (scales 0.75 / 1.0 / 1.25 / 1.5 + horizontal flip, softmax-averaged).
""")
code(r"""
BEST_SEM = cmp.index[0]; EPOCHS_FINAL = 1 if SMOKE else 50
print(f"Selected architecture: {BEST_SEM} (hold-out mIoU {cmp.loc[BEST_SEM, 'holdout_mIoU']:.2f}%), retraining for {EPOCHS_FINAL} epochs")
best_sem, h_final, secs = train_sem(BEST_SEM, EPOCHS_FINAL, tag="FINAL", eval_every=2)
h_final.to_csv(OUT / "semantic_final_history.csv", index=False)

TTA = dict(scales=(0.75, 1.0, 1.25, 1.5), flip=True)
r_plain = evaluate_sem(best_sem, SPLITS["val"], keep_per_image=True)
r_tta   = evaluate_sem(best_sem, SPLITS["val"], **TTA)
final_sem = pd.DataFrame({
    f"{BEST_SEM} ({EPOCHS_CMP} ep, comparison run)": {k: 100 * sem_results[BEST_SEM][k] for k in ["mIoU", "pixel_acc", "mean_acc"]},
    f"{BEST_SEM} ({EPOCHS_FINAL} ep)":               {k: 100 * r_plain[k] for k in ["mIoU", "pixel_acc", "mean_acc"]},
    f"{BEST_SEM} ({EPOCHS_FINAL} ep) + TTA":         {k: 100 * r_tta[k] for k in ["mIoU", "pixel_acc", "mean_acc"]},
}).T.round(2)
final_sem.to_csv(OUT / "semantic_final.csv"); display(final_sem)
print(f"training time {secs/60:.1f} min")
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].plot(h_final.epoch, h_final.train_loss, "o-", ms=3, label="train loss"); a2 = ax[0].twinx()
hh = h_final.dropna(); a2.plot(hh.epoch, 100 * hh.holdout_mIoU, "s-", c="C1", ms=3, label="hold-out mIoU"); a2.set_ylabel("mIoU (%)")
ax[0].set_xlabel("epoch"); ax[0].set_title(f"Final {BEST_SEM}: learning curve"); ax[0].legend(loc="center right"); a2.legend(loc="lower right")
cmn = r_tta["cm"] / r_tta["cm"].sum(1, keepdims=True).clip(1)
im = ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1); plt.colorbar(im, ax=ax[1], fraction=.046)
ax[1].set_xticks(range(NC)); ax[1].set_xticklabels(VOC_CLASSES, rotation=90, fontsize=8); ax[1].set_yticks(range(NC)); ax[1].set_yticklabels(VOC_CLASSES, fontsize=8)
ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title("Row-normalised confusion matrix (VOC val, TTA)")
plt.tight_layout(); savefig("07_semantic_final_curve_cm")

off = cmn.copy(); np.fill_diagonal(off, 0)
top = sorted([(off[i, j], VOC_CLASSES[i], VOC_CLASSES[j]) for i in range(NC) for j in range(NC) if i != j], reverse=True)[:8]
print("Most frequent confusions (true -> predicted, share of the true class's pixels):")
for v, a, b in top: print(f"  {a:12s} -> {b:12s} {100*v:5.1f}%")
per_cls = pd.Series(100 * r_tta["iou"], index=VOC_CLASSES).sort_values()
print("\nWorst classes:", per_cls.head(4).round(1).to_dict()); print("Best classes:", per_cls.tail(4).round(1).to_dict())
""")

code(r"""
pi = np.array(r_plain["per_image"]); order = np.argsort(pi)
show = {"best": [SPLITS["val"][k] for k in order[-4:][::-1]], "worst": [SPLITS["val"][k] for k in order[:4]]}
for kind, ids_ in show.items():
    fig, ax = plt.subplots(len(ids_), 4, figsize=(13, 3.0 * len(ids_)))
    ax = np.atleast_2d(ax)
    for r, i in enumerate(ids_):
        g = load_cls(i); p = sem_pred(best_sem, i, **TTA); err = (p != g) & (g != IGNORE)
        ov = (0.55 * load_rgb(i) + 0.45 * colorize(p)).astype(np.uint8)
        ax[r, 0].imshow(load_rgb(i)); ax[r, 1].imshow(colorize(g)); ax[r, 2].imshow(ov); ax[r, 3].imshow(err, cmap="Reds")
        ax[r, 0].set_ylabel(f"{i}\nmIoU {100*pi[SPLITS['val'].index(i)]:.0f}%", fontsize=9)
    for c, t in enumerate(["image", "ground truth", "prediction (overlay)", "error pixels"]): ax[0, c].set_title(t)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    plt.suptitle(f"{BEST_SEM}: {kind} predictions on VOC val", y=1.0); plt.tight_layout(); savefig(f"08_semantic_{kind}")
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 7. Instance segmentation: Mask R-CNN (ResNet-50-FPN v2)

Two-stage pipeline: the backbone and FPN extract multi-scale features, the **RPN** proposes boxes, **RoIAlign** crops features for each proposal, the box head classifies and refines the box, and the **mask head** (4 conv + deconv) predicts a 28x28 mask for each RoI, which is pasted back at image resolution.
The COCO-pretrained model is fine-tuned with new 21-class box and mask predictors. Training: SGD (momentum 0.9, lr 0.01, warm-up, step decay at 70 % / 90 %), batch 4, multi-scale training (shorter side 480-640), horizontal flip, mixed precision.
""")
code(r"""
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

class VOCInstance(torch.utils.data.Dataset):
    def __init__(self, ids, train): self.ids, self.train = ids, train
    def __len__(self): return len(self.ids)
    def __getitem__(self, k):
        i = self.ids[k]; im = load_rgb(i); inst = instances_of(i)
        masks = np.stack([m for _, m in inst]) if inst else np.zeros((0, *im.shape[:2]), bool)
        if self.train and random.random() < 0.5: im, masks = im[:, ::-1], masks[:, :, ::-1]
        boxes = []
        for m in masks:
            ys, xs = np.where(m); boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor([c for c, _ in inst], dtype=torch.int64),
             "masks": torch.from_numpy(np.ascontiguousarray(masks)).to(torch.uint8)}
        return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255, t

def make_maskrcnn():
    m = maskrcnn_resnet50_fpn_v2(weights=None if OFFLINE else "DEFAULT", min_size=(480, 512, 544, 576, 608, 640), max_size=1000,
                                 box_detections_per_img=100)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NC)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, NC)
    return m
collate = lambda b: tuple(zip(*b))

@torch.no_grad()
def maskrcnn_predict(model, ids, score_thr=0.001):
    model.eval(); model.transform.min_size = (576,); res = []; t_inf = 0
    for n, i in enumerate(tqdm(ids, desc="Mask R-CNN predict", leave=False), 1):
        x = torch.from_numpy(load_rgb(i)).permute(2, 0, 1).float().div(255).to(DEVICE)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"): o = model([x])[0]
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t_inf += time.time() - t
        ms = (o["masks"][:, 0] > 0.5).cpu().numpy()
        for s, l, m in zip(o["scores"].tolist(), o["labels"].tolist(), ms):
            if s < score_thr: continue
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
            res.append({"image_id": n, "category_id": int(l), "segmentation": rle, "score": float(s), "bbox": [float(v) for v in mask_utils.toBbox(rle)]})
    model.transform.min_size = (480, 512, 544, 576, 608, 640)
    return res, len(ids) / max(t_inf, 1e-9)

def coco_eval(res, split, iou_type="segm", quiet=True):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(COCO_DIR / f"{split}.json"))
        if not res: return None
        dt = gt.loadRes(res); E = COCOeval(gt, dt, iou_type); E.evaluate(); E.accumulate()
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()): E.summarize()
    else: E.summarize()
    return E

def ap_summary(E):
    s = E.stats if E is not None else np.zeros(12); return {"AP": 100 * s[0], "AP50": 100 * s[1], "AP75": 100 * s[2], "AP_small": 100 * s[3], "AP_medium": 100 * s[4], "AP_large": 100 * s[5], "AR100": 100 * s[8]}
def per_class_ap(E):
    if E is None: return {c: 0.0 for c in VOC_CLASSES[1:]}
    p = E.eval["precision"][:, :, :, 0, -1]                     # [iou, recall, class]
    return {VOC_CLASSES[c]: 100 * float(np.mean(p[:, :, k][p[:, :, k] > -1])) if (p[:, :, k] > -1).any() else float("nan")
            for k, c in enumerate(E.params.catIds)}
""")

code(r"""
MRCNN_EPOCHS = 1 if SMOKE else 14
seed_all(0); mrcnn = make_maskrcnn().to(DEVICE)
dl = torch.utils.data.DataLoader(VOCInstance(SPLITS["train"], True), batch_size=4 if not SMOKE else 2, shuffle=True,
                                 num_workers=NUM_WORKERS, collate_fn=collate, drop_last=True, persistent_workers=NUM_WORKERS > 0)
params = [p for p in mrcnn.parameters() if p.requires_grad]
opt = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
total = MRCNN_EPOCHS * len(dl); warm = min(500, len(dl))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / warm) * (0.1 ** ((t >= 0.7 * total) + (t >= 0.9 * total))))
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
mr_hist, t0, best_ap = [], time.time(), -1
for ep in range(1, MRCNN_EPOCHS + 1):
    mrcnn.train(); agg = {}
    for ims, tgts in tqdm(dl, desc=f"Mask R-CNN ep{ep}", leave=False):
        ims = [x.to(DEVICE) for x in ims]; tgts = [{k: v.to(DEVICE) for k, v in t.items()} for t in tgts]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            ld = mrcnn(ims, tgts)
        loss = sum(ld.values())
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 10.0); scaler.step(opt); scaler.update(); sched.step()
        for k, v in ld.items(): agg[k] = agg.get(k, 0) + v.item() / len(dl)
    row = {"epoch": ep, "loss": sum(agg.values()), **agg}
    if ep % 2 == 0 or ep == MRCNN_EPOCHS:
        res, _ = maskrcnn_predict(mrcnn, SPLITS["holdout"]); E = coco_eval(res, "holdout")
        row["holdout_mask_AP"] = 100 * E.stats[0] if E else 0.0
        if row["holdout_mask_AP"] > best_ap: best_ap = row["holdout_mask_AP"]; torch.save(mrcnn.state_dict(), OUT / "weights" / "maskrcnn_r50fpnv2_voc.pth")
    mr_hist.append(row)
    print(f"ep {ep:2d}/{MRCNN_EPOCHS}  loss {row['loss']:.4f}  hold-out mask AP {row.get('holdout_mask_AP', float('nan')):.2f}  [{(time.time()-t0)/60:.1f} min]")
mr_hist = pd.DataFrame(mr_hist); mr_hist.to_csv(OUT / "maskrcnn_history.csv", index=False); MRCNN_MIN = (time.time() - t0) / 60
mrcnn.load_state_dict(torch.load(OUT / "weights" / "maskrcnn_r50fpnv2_voc.pth", map_location=DEVICE))

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for k in [c for c in mr_hist.columns if c.startswith("loss_")]: ax[0].plot(mr_hist.epoch, mr_hist[k], marker=".", label=k)
ax[0].set_title("Mask R-CNN training losses"); ax[0].legend(fontsize=8); ax[0].set_xlabel("epoch")
hh = mr_hist.dropna(subset=["holdout_mask_AP"]); ax[1].plot(hh.epoch, hh.holdout_mask_AP, "o-"); ax[1].set_title("Hold-out mask AP (%)"); ax[1].set_xlabel("epoch")
plt.tight_layout(); savefig("09_maskrcnn_curves")
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 8. Instance segmentation: YOLOv11-seg

Single-stage, anchor-free detector (C3k2 backbone, SPPF + C2PSA attention, PAN neck). The segmentation head adds a **prototype branch** (32 prototype masks at 1/4 resolution), and every detection predicts 32 coefficients that linearly combine the prototypes into its mask (the YOLACT idea). There is no RoI stage, so inference cost does not grow with the number of objects.
`yolo11m-seg` (COCO-pretrained, about 22 M parameters) is fine-tuned for 60 epochs at 640 px with mosaic, mixup-free default augmentation, a cosine LR schedule and AMP.
""")
code(r"""
if yolo_proc is not None:
    print("waiting for background YOLO training ...")
    while yolo_proc.poll() is None: time.sleep(30)
    print("exit code", yolo_proc.returncode)
else:
    t0 = time.time(); r = subprocess.run([sys.executable, str(yolo_script)], stdout=open(YOLO_LOG, "w"), stderr=subprocess.STDOUT)
    print("exit code", r.returncode, f"({(time.time()-t0)/60:.1f} min)")
print("".join(open(YOLO_LOG).readlines()[-15:]))
YRUN = WORK / "yolo_runs" / "voc"
yres = pd.read_csv(YRUN / "results.csv"); yres.columns = [c.strip() for c in yres.columns]
yres.to_csv(OUT / "yolo_training_history.csv", index=False)
YOLO_MIN = yres["time"].iloc[-1] / 60 if "time" in yres else float("nan")
shutil.copy(YRUN / "weights" / "best.pt", OUT / "weights" / "yolo11m_seg_voc_best.pt")

fig, ax = plt.subplots(1, 3, figsize=(17, 3.8))
for k in ["train/box_loss", "train/seg_loss", "train/cls_loss"]:
    if k in yres: ax[0].plot(yres.epoch, yres[k], label=k)
for k in ["val/box_loss", "val/seg_loss", "val/cls_loss"]:
    if k in yres: ax[1].plot(yres.epoch, yres[k], label=k)
for k in ["metrics/mAP50(M)", "metrics/mAP50-95(M)", "metrics/mAP50-95(B)"]:
    if k in yres: ax[2].plot(yres.epoch, 100 * yres[k], label=k)
ax[0].set_title("YOLOv11-seg train losses"); ax[1].set_title("hold-out losses"); ax[2].set_title("hold-out mAP (%), Ultralytics")
for a in ax: a.legend(fontsize=8); a.set_xlabel("epoch")
plt.tight_layout(); savefig("10_yolo_curves")
""")

code(r"""
from ultralytics import YOLO
yolo = YOLO(str(OUT / "weights" / "yolo11m_seg_voc_best.pt"))
def yolo_predict(ids, conf=0.001):
    res, t_inf = [], 0
    for n, i in enumerate(tqdm(ids, desc="YOLO predict", leave=False), 1):
        im = cv2.imread(str(img_path(i)))
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t = time.time(); o = yolo.predict(im, imgsz=640, conf=conf, iou=0.6, max_det=100, retina_masks=True, verbose=False, half=DEVICE.type == "cuda", device=0 if NGPU else "cpu")[0]
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t_inf += time.time() - t
        if o.masks is None: continue
        ms = o.masks.data.cpu().numpy() > 0.5
        for s, c, m in zip(o.boxes.conf.tolist(), o.boxes.cls.tolist(), ms):
            if m.shape != im.shape[:2]: m = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            rle = mask_utils.encode(np.asfortranarray(m.astype(np.uint8))); rle["counts"] = rle["counts"].decode()
            res.append({"image_id": n, "category_id": int(c) + 1, "segmentation": rle, "score": float(s), "bbox": [float(v) for v in mask_utils.toBbox(rle)]})
    return res, len(ids) / max(t_inf, 1e-9)
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 9. Instance segmentation: comparison on VOC val

Both models are scored by **the same pycocotools COCOeval** against the same ground truth built in Section 3, at the original image resolution. This is fairer than comparing Ultralytics' built-in metric with torchvision's.
""")
code(r"""
mr_res, mr_fps = maskrcnn_predict(mrcnn, SPLITS["val"])
yo_res, yo_fps = yolo_predict(SPLITS["val"])
print("Mask R-CNN, mask AP on VOC val:"); E_mr = coco_eval(mr_res, "val", "segm", quiet=False)
print("\nYOLOv11m-seg, mask AP on VOC val:"); E_yo = coco_eval(yo_res, "val", "segm", quiet=False)
E_mr_b, E_yo_b = coco_eval(mr_res, "val", "bbox"), coco_eval(yo_res, "val", "bbox")

inst_cmp = pd.DataFrame({
    "Mask R-CNN R50-FPN v2": {**{f"mask_{k}": v for k, v in ap_summary(E_mr).items()}, "box_AP": ap_summary(E_mr_b)["AP"],
                              "params_M": count_params(mrcnn), "FPS": mr_fps, "train_min": MRCNN_MIN},
    "YOLOv11m-seg":          {**{f"mask_{k}": v for k, v in ap_summary(E_yo).items()}, "box_AP": ap_summary(E_yo_b)["AP"],
                              "params_M": sum(p.numel() for p in yolo.model.parameters()) / 1e6, "FPS": yo_fps, "train_min": YOLO_MIN},
}).T.round(2)
inst_cmp.index.name = "model"; inst_cmp.to_csv(OUT / "instance_comparison.csv")
print("\nAP in %, FPS = end-to-end single-image inference on VOC val images (T4, fp16), incl. pre/post-processing")
display(inst_cmp)

pc = pd.DataFrame({"Mask R-CNN": per_class_ap(E_mr), "YOLOv11m-seg": per_class_ap(E_yo)}).round(1)
pc.to_csv(OUT / "instance_per_class_ap.csv")
fig, ax = plt.subplots(1, 2, figsize=(19, 4.4), gridspec_kw={"width_ratios": [3, 1]})
pc.plot.bar(ax=ax[0], width=0.8); ax[0].set_ylabel("mask AP@[.5:.95] (%)"); ax[0].set_title("Per-class mask AP, VOC val"); ax[0].tick_params(axis="x", rotation=60)
sz = inst_cmp[["mask_AP_small", "mask_AP_medium", "mask_AP_large"]].T; sz.index = ["small", "medium", "large"]
sz.plot.bar(ax=ax[1]); ax[1].set_title("Mask AP by object size"); ax[1].tick_params(axis="x", rotation=0)
plt.tight_layout(); savefig("11_instance_per_class")
BEST_INST = inst_cmp["mask_AP"].idxmax(); print("Best instance model (mask AP):", BEST_INST)
""")

code(r"""
def draw_instances(i, res_by_img, n, thr=0.5):
    im = load_rgb(i).astype(np.float32); rng_ = np.random.RandomState(1)
    for d in sorted(res_by_img.get(n, []), key=lambda d: d["score"]):
        if d["score"] < thr: continue
        m = mask_utils.decode(d["segmentation"]).astype(bool); c = rng_.randint(60, 255, 3)
        im[m] = 0.45 * im[m] + 0.55 * c
        x, y, w, h = map(int, d["bbox"]); cv2.rectangle(im, (x, y), (x + w, y + h), c.tolist(), 2)
        cv2.putText(im, f"{VOC_CLASSES[d['category_id']]} {d['score']:.2f}", (x, max(y - 4, 10)), 0, 0.5, c.tolist(), 2)
    return im.clip(0, 255).astype(np.uint8)
group = lambda res: {n: [d for d in res if d["image_id"] == n] for n in {d["image_id"] for d in res}}
g_mr, g_yo = group(mr_res), group(yo_res)
# pick crowded images, where instance separation matters most
crowd = audit[audit.split == "val"].sort_values("n_inst", ascending=False).id.tolist()
vis = (crowd[:3] + SPLITS["val"][10:13]) if not SMOKE else SPLITS["val"][:2]
fig, ax = plt.subplots(len(vis), 3, figsize=(15, 4 * len(vis)))
for r, i in enumerate(vis):
    n = SPLITS["val"].index(i) + 1
    ax[r, 0].imshow(inst_colorize(load_obj(i))); ax[r, 1].imshow(draw_instances(i, g_mr, n)); ax[r, 2].imshow(draw_instances(i, g_yo, n))
    ax[r, 0].set_ylabel(i)
for c, t in enumerate(["instance ground truth", "Mask R-CNN (score > 0.5)", "YOLOv11m-seg (score > 0.5)"]): ax[0, c].set_title(t)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); savefig("12_instance_qualitative")
""")

# ----------------------------------------------------------------------------------------------
md(r"""
## 10. Semantic vs instance segmentation on the same images
Semantic segmentation gives every *person* pixel the same label. Instance segmentation separates *person #1* from *person #2*, but it only labels the objects it detects and leaves the rest as background.
""")
code(r"""
best_inst_res = g_mr if BEST_INST.startswith("Mask") else g_yo
vis = crowd[3:6] if not SMOKE else SPLITS["val"][:2]
fig, ax = plt.subplots(len(vis), 3, figsize=(15, 4 * len(vis)))
for r, i in enumerate(vis):
    n = SPLITS["val"].index(i) + 1
    ax[r, 0].imshow(load_rgb(i)); ax[r, 1].imshow((0.5 * load_rgb(i) + 0.5 * colorize(sem_pred(best_sem, i, **TTA))).astype(np.uint8))
    ax[r, 2].imshow(draw_instances(i, best_inst_res, n))
for c, t in enumerate(["image", f"semantic: {BEST_SEM} (+TTA)", f"instance: {BEST_INST}"]): ax[0, c].set_title(t)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); savefig("13_semantic_vs_instance")
""")

# ----------------------------------------------------------------------------------------------
md("## 11. Summary and saved outputs")
code(r"""
summary = {
    "student": {"name": "Bilal Ahmad", "reg_no": "2023162"},
    "dataset": {"name": "Pascal VOC 2012", **{k: len(v) for k, v in SPLITS.items()}},
    "semantic": {"comparison_epochs": EPOCHS_CMP, "comparison": cmp.reset_index().to_dict("records"),
                 "best_architecture": BEST_SEM, "final_epochs": EPOCHS_FINAL, "final": final_sem.reset_index().to_dict("records"),
                 "final_per_class_iou_tta": dict(zip(VOC_CLASSES, (100 * r_tta["iou"]).round(2).tolist()))},
    "instance": {"comparison": inst_cmp.reset_index().to_dict("records"), "best_model": BEST_INST,
                 "per_class_mask_ap": pc.reset_index().to_dict("records")},
    "runtime_min": (time.time() - T0) / 60, "gpus": [torch.cuda.get_device_name(i) for i in range(NGPU)],
}
json.dump(summary, open(OUT / "results_summary.json", "w"), indent=2, default=float)
print(f"Semantic: best = {BEST_SEM}; VOC val mIoU = {final_sem.iloc[1]['mIoU']:.2f}% ({final_sem.iloc[2]['mIoU']:.2f}% with TTA)")
print(f"Instance: best = {BEST_INST}; VOC val mask AP = {inst_cmp.loc[BEST_INST, 'mask_AP']:.2f}% (AP50 {inst_cmp.loc[BEST_INST, 'mask_AP50']:.2f}%)")
print(f"Total runtime: {summary['runtime_min']:.1f} min")
for p in sorted(OUT.rglob("*")):
    if p.is_file(): print(f"{p.relative_to(OUT)}  ({p.stat().st_size/1e6:.1f} MB)")
""")

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}, "accelerator": "GPU"}
out = Path(__file__).with_name("image_segmentation_voc.ipynb"); nbf.write(nb, out); print("wrote", out, len(cells), "cells")
