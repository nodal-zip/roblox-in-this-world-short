# Roblox Studio — "In This World..." Viral Short

Programmatically rendered **720×1280 HD (9:16, 30fps, H.264 + AAC)** Roblox-style storytelling Short inspired by the viral *"In this world..."* genre.

## Watch / Download
- **Video File:** [`roblox-in-this-world.mp4`](./roblox-in-this-world.mp4)
- **Script:**
  > *"In this world, everyone is born with a glowing number above their head. That number is how many lies you have left before you vanish forever. Most players start with one hundred. My best friend had fifty. But when I looked in the mirror today, my counter said zero. And the scariest part? I just told him... I'm fine."*

## Tech Stack
- **Visual Engine:** Python (Pillow + NumPy) — 3D-extruded blocky R6 avatars, perspective Roblox studded baseplate, glowing overhead BillboardGui counters, mirror reflection scene, glitch chromatic aberration, and active-word viral captions.
- **Voiceover:** ElevenLabs (`Brian` — Multilingual v2).
- **Sound Design:** Synthesized dark minor pad, heartbeat pulse, and sub-bass drop mixed via FFmpeg (`libx264` + `aac`).

## Re-render Locally
```bash
pip install pillow numpy scipy imageio-ffmpeg
python render_roblox_short.py
```
