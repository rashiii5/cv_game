# Vision Pose Games 
Interactive Dual Game using Computer Vision (Pose Tracking) — Touchless gameplay using a webcam.

## Overview
Vision Pose Games is a real-time computer vision project that uses **MediaPipe Pose** and **OpenCV** to detect body landmarks and map both palms to on-screen cursors. The user can play two mini-games without touching the keyboard/mouse:

1. **Touch Targets** – touch a fixed number of targets as fast as possible.
2. **Clean Screen** – clean a fog/dirty overlay until the required cleanliness threshold is reached.

The menu and end screens are also interactive using **palm hover + hold selection**, making the whole experience touchless.

---

## Features
- Real-time webcam interaction using **OpenCV**
- Full pose skeleton overlay using **MediaPipe Pose**
- Palm-centered interaction (not wrist-based)
- Dual-hand support (both palms)
- Smooth tracking + speed boost (reduced lag)
- Countdown timer (3..2..1..GO)
- Collision detection + target spawning
- Cleaning mask erasing + progress bar
- Best-time tracking for both games (session best)
- Interactive UI buttons using palm hover-and-hold

---

## Tech Stack
- Python 3.11+
- OpenCV
- MediaPipe Pose
- NumPy

---

## Installation

### 1) Clone the project
```bash
git clone <your_repo_url>
cd vision_pose_games
