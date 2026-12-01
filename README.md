# Autonomous ISR Drone: Find a Person from a Photo

> Upload one photo of a person; the drone finds them in its live camera feed.

On-board target re-identification for an autonomous surveillance (ISR) drone. The operator uploads a single photo of a person; the drone's **Jetson Orin Nano** scans the live camera feed, finds that person among everyone in view, and locks on so the flight controller can follow them.

It runs fully on the edge: **YOLOv8n** and Apple's **MobileCLIP-S0** image encoder are both compiled to **TensorRT FP16** engines, and every candidate in a frame is embedded in a single batched call.

**Contents:** [At a glance](#at-a-glance) · [Technical overview](#technical-overview) · [In depth](#in-depth) · [Getting started](#getting-started)

---

## At a glance

**What it is.** The target-finding module of an autonomous surveillance drone. Given a single reference photo, it scans every person in the camera view, scores how closely each matches, and locks on to the right one.

**Why it matters.** Finding a specific person in a crowd from the air has to run on the drone itself, in real time, on a small computer. This module is built around that constraint.

**Highlights**

- YOLOv8n and MobileCLIP-S0 both compiled to TensorRT FP16
- All candidates embedded in one batched call per frame instead of one call per person
- Fused score: appearance embedding 0.55, colour histogram 0.30, spatial coherence 0.15
- Lock after 3 agreeing frames, release after 8 missed frames

**Stack:** Python, YOLOv8, MobileCLIP, TensorRT, ONNX, OpenCV, NVIDIA Jetson

---

## Technical overview

![Architecture: YOLOv8n and MobileCLIP-S0 on TensorRT, batched embedding, fused score and lock logic](docs/images/isr_reid_architecture.png)

*On-board re-identification pipeline on the Jetson Orin Nano.*


### How it works

```mermaid
flowchart LR
    P[Uploaded target photo] --> E0[MobileCLIP-S0<br/>target embedding]
    F[Live frame] --> Y[YOLOv8n TensorRT<br/>person detections]
    Y --> C[Crop every candidate]
    C --> E1[MobileCLIP-S0<br/>one batched TensorRT call]
    E0 --> SIM
    E1 --> SIM[Cosine similarity<br/>weight 0.55]
    C --> H[HSV histogram<br/>Bhattacharyya, weight 0.30]
    Y --> SP[Spatial coherence<br/>weight 0.15]
    SIM --> FUSE[Fused score]
    H --> FUSE
    SP --> FUSE
    FUSE -->|score > 0.55 for 3 frames| LOCK[Lock onto track ID]
    LOCK -->|missing 8 frames| SEARCH[Back to search]
```

1. **Detect** every person in the frame with YOLOv8n.
2. **Embed** all crops at once with MobileCLIP (dynamic batch 1 to 10), instead of one model call per crop.
3. **Fuse** three cues: appearance embedding, colour histogram, and how close the candidate is to the last known position.
4. **Lock** only after three consecutive frames agree, and drop the lock after eight frames without a match, which stops the target from jumping between similar-looking people.

#### Why MobileCLIP instead of SiamFC

The first version used SiamFC, which needs one forward pass per candidate patch. MobileCLIP-S0 is about 30 MB, produces 512-dimensional normalised embeddings, and embeds the whole batch of candidates in one TensorRT call, which is much faster on the Jetson and gives more stable similarity scores.

### Tech stack

Python · YOLOv8 · MobileCLIP · TensorRT · ONNX · OpenCV · NVIDIA Jetson Orin Nano

---

## In depth

### Roadmap

- [ ] Validate FP16 engine output against the PyTorch model on real footage
- [ ] Calibrate similarity scores across similar-looking people
- [ ] Add click-to-track mode

---

## Getting started

### Build the MobileCLIP engine (one time)

Export the image encoder from Apple's `ml-mobileclip` package to ONNX, then:

```bash
trtexec --onnx=mobileclip_s0_image_encoder.onnx \
        --saveEngine=mobileclip_s0_fp16.engine \
        --fp16 \
        --minShapes=images:1x3x256x256 \
        --optShapes=images:5x3x256x256 \
        --maxShapes=images:10x3x256x256
```

### Run

```bash
python3 upload_picture_tracker.py
```

Needs `yolov8n.engine`, `mobileclip_s0_fp16.engine`, a `target.jpg` and a `test_footage.mp4` in the working directory. Settings are at the top of the script.

| File | Purpose |
|------|---------|
| `upload_picture_tracker.py` | Detection, batched scoring, fusion and lock logic |
| `mobileclip_embedder.py` | TensorRT wrapper for the MobileCLIP image encoder |

---

## Related repos

This is the target-finding module of a larger drone system:

- [Drone-GCS-](https://github.com/hassan-hfk/Drone-GCS-): ground control station that uploads the target photo and shows tracker state
- [Jetson_Orin_Nano_Trackers](https://github.com/hassan-hfk/Jetson_Orin_Nano_Trackers): classical-feature trackers and click-to-track
- [Siamrpn-Webcam-Tracker](https://github.com/hassan-hfk/Siamrpn-Webcam-Tracker): click-to-track with SiamRPN
