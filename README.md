<div align="center">

# 🤖🛡️ Privacy-Aware Robot Vision

**A perception front-end for social robots in public spaces. It obscures bystanders' faces before any frame is displayed, saved or used, and records only how many people are present.**

[![CI](https://github.com/Ahmed8881/privacy-aware-robot-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed8881/privacy-aware-robot-vision/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-red)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## Why this exists

Social robots are moving into libraries, malls, campuses and hospitals. Their cameras capture **everyone nearby**, not just the person interacting with them. Bystanders never agreed to this, often can't tell what is being recorded, and have no way to opt out.

Research on telepresence robots already recommends **background masking** and a **visible recording indicator** so that people sharing the space can see what the robot captures ([Elmimouni et al., IJHCS 2024](https://doi.org/10.1016/j.ijhcs.2024.103318)). This project applies those recommendations to autonomous social robots in public spaces. It is meant as a testbed for studying what bystanders expect from robots that respect privacy.

## Design principles

| Principle | Implementation |
|---|---|
| **Privacy by default** | Every detected face is obscured. Nobody is opted in automatically |
| **Fail closed** | If face detection errors, the whole frame is blanked rather than passed through |
| **Data minimisation** | The log records only `timestamp, people_count`: no images, embeddings or identities |
| **No raw storage** | `--out` writes the *anonymised* video. Raw frames never reach the disk |
| **Legible to bystanders** | An always-on banner says `ANONYMISED · raw video not stored · people: N` |
| **Studyable** | Three obscuring styles (`blur`, `pixelate`, `mask`), so their effect on bystanders can be compared |
| **Supply-chain integrity** | The YuNet model is downloaded once and **verified by SHA-256**. A tampered file is deleted and rejected |

### Why YuNet and not a Haar cascade?
An earlier version used OpenCV's Haar cascade. It misses profile and poorly lit faces, and it has documented skin-tone disparities. **In a privacy filter, a missed face is a leaked identity**, so detector bias becomes a fairness problem. YuNet is a small CNN detector that is considerably more robust. It is still not perfect; see the limitations below.

```mermaid
flowchart LR
  C[Camera frame] --> D{YuNet face detection}
  D -->|boxes| O[Obscure faces<br/>blur / pixelate / mask]
  D -->|error| X[Blank frame<br/>fail closed]
  O --> B[Status banner]
  X --> B
  B --> V[Display / anonymised video / robot behaviour]
  D -->|count only| L[(presence_log.csv)]
```

## Quick start

```bash
git clone https://github.com/Ahmed8881/privacy-aware-robot-vision && cd privacy-aware-robot-vision
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install opencv-python                          # optional: needed for the live preview window

python privacy_filter.py                           # webcam, press q to quit
python privacy_filter.py --source clip.mp4 --mode pixelate --out anon.mp4 --no-show
python -m pytest -q
```

## Proposed study (protocol, not yet conducted)

**RQ1:** Which obscuring style and indicator make bystanders comfortable sharing space with a camera-equipped robot?
**RQ2:** What would bystanders need in order to consent, or to opt out, in the moment?

- **Design:** within subjects, 4 conditions (no anonymisation, blur, pixelate, mask). Participants see the robot's live view on its screen in a semi-public setting such as a campus lobby.
- **Participants:** 12–20 adults, with diversity in age, culture and comfort with technology.
- **Measures:** perceived privacy and comfort (Likert), willingness to approach, and short semi-structured interviews analysed thematically.
- **Ethics:** informed consent, no raw video retained, signage for non-participants, and REB approval before running.

## Limitations

- **Detection is never perfect.** YuNet still misses some faces (extreme angles, occlusion, small faces far away). Before any real deployment, check error rates across demographic groups.
- It obscures **faces only**. Bodies, clothing, gait and voice can still identify someone.
- **Opt-in consent is not implemented.** A gesture or QR-based opt-in, and how the robot shows it has noticed, are open design questions.
- Banner text is in English only, and a screen banner can't reach blind or low-vision bystanders. A spoken or tactile indicator is future work.

## Security

Runs fully offline after the first model download, opens no network listeners, and pins both the model (SHA-256) and the dependencies. CI runs with a read-only token, and Dependabot is enabled. See [SECURITY.md](SECURITY.md).

## Author

**Muhammad Ahmed Butt**: [GitHub](https://github.com/Ahmed8881) · [Portfolio](https://ahmed-butt.vercel.app/)
MIT licensed. YuNet model © its authors, distributed through [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
