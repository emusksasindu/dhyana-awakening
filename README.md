# DHYĀNA: The Awakening

A third-person, over-the-shoulder 3D action-adventure vertical slice built in **Rust + Bevy 0.15** and compiled to **WebAssembly / WebGL2**, with rigged 3D warriors and photoscanned sanctuary assets assembled via **Blender CLI**.

**Live Playable Link:** https://emusksasindu.github.io/dhyana-awakening/

---

## Developing on Your PC

### 1. Clone the repository
```bash
git clone https://github.com/emusksasindu/dhyana-awakening.git
cd dhyana-awakening
```

### 2. Prerequisites
- Install [Rust](https://rustup.rs/) (`rustup`, `cargo`)
- Add the WebAssembly target and install `trunk`:
```bash
rustup target add wasm32-unknown-unknown
cargo install trunk
```

### 3. Run locally in browser (live reload)
```bash
trunk serve
```
Then open `http://127.0.0.1:8080` in Chrome/Edge/Firefox.

### 4. Run natively on PC GPU (fastest iteration)
```bash
cargo run --release
```

### 5. Edit 3D models / animations (optional)
The Blender Python scripts in `scripts/blender/` generate the rigged `.glb` files in `assets/models/`:
- `scripts/blender/rig_realistic_warriors.py` — Hero & Rival rigging and martial/meditation/KO animations
- `scripts/blender/build_arena.py` — Sanctuary environment (stone dais, rocks, grass, ferns, lamps)
- `scripts/blender/build_characters.py` — Anatomical X-Ray Kundalini spine & chakras (`xray_skeleton.glb`)

---

## Automatic Deployment (100% Free)
Whenever you push changes to the `main` branch:
```bash
git add .
git commit -m "Update gameplay / visuals"
git push origin main
```
GitHub Actions (`.github/workflows/deploy.yml`) automatically runs `trunk build --release` on a free public-repo runner and updates **https://emusksasindu.github.io/dhyana-awakening/** within a few minutes.

> **Note:** GitHub Actions is **100% free with unlimited minutes** as long as this repository remains **public**.
