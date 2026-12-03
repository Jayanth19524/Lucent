# Lucent

Real-time game video enhancement for Apple Silicon Macs. Plays a capture card (or any window,
such as PS Remote Play, chiaki-ng or Moonlight) through a low-latency Metal pipeline:

NV12 → RGB (GPU) → repeat detection → AI frame generation (RIFE, Core ML) → MetalFX spatial upscale → contrast-adaptive sharpen → screen

## Build and run

```bash
./build.sh && open Lucent.app
```

Needs an Apple Silicon Mac, macOS 14+ and Xcode (or the Command Line Tools). The app is signed
locally (ad hoc) by `build.sh`, so a copy built on your own Mac opens without Gatekeeper warnings.
If you copy a built `Lucent.app` to another Mac, right-click it → Open the first time, or run
`xattr -dr com.apple.quarantine Lucent.app`. First launch asks for Camera and Microphone (capture card video and
audio). Window capture asks for Screen Recording.

## Modes

Pick a mode with one key; a short note at the bottom of the picture confirms what changed.

| Key | Mode | What it does |
|---|---|---|
| 1 | Smooth 60 | AI frame generation 30 → 60 fps, sharpest picture (default) |
| 2 | Smooth 120 | AI frame generation 30 → 120 fps; needs a 120 Hz screen |
| 3 | Fast Response | No frame generation, lowest delay; upscale and sharpen stay on |
| 4 | Original | The capture untouched, for comparing |
| Tab | Next mode | |

Stats, the pacing graph and frame markers start hidden every launch, so nothing covers the game.

## Keys

| Key | Action |
|---|---|
| G | Frame generation on/off (30 fps games → 60) |
| A | AI (RIFE) vs fast block-matching frame generation |
| U | Upscale on/off |
| [ / ] | Sharpen less / more |
| C | Compare: left half original, right half enhanced |
| V | V-Sync on/off (off = lowest latency, may tear) |
| H | 120 fps output: 3 generated frames per 30 fps game frame (needs a 120 Hz screen) |
| T | Frame pacing graph: one bar per frame shown; even bars = smooth |
| M | Frame markers: colour blocks that change every frame, for a slow-motion phone video check |
| O | Render at 1080p (default; the screen scales it up) or at the screen's full resolution |
| S | Stats overlay (hidden at launch) |
| F | Full screen |
| P | Save picture to ~/Pictures/Lucent |
| ⌘1…9 | Capture device · ⌘⇧W capture a window |

## Frame generation

A PS5 always sends 60 Hz; a 30 fps game (GTA 6) repeats every frame. Lucent detects the repeats on the
GPU and replaces each one with a generated in-between frame.

**AI mode (default):** RIFE 4.25 lite, the same family of model Veyra offers, converted to Core ML and run on
the GPU at 768×512 (~10 ms per frame on an M3 Max). It outputs motion + a blend mask; Lucent warps and blends
the full-resolution frames in Metal. Inputs/outputs are shared IOSurfaces (no CPU copies). Where both real
frames are identical (HUD, minimap) the still pixel is kept. Because the AI takes ~10 ms, every frame is
presented a fixed delay after it arrives, so generated and real frames stay one signal frame apart.
Rebuild the model with `tools/rife/convert.py 768 512` (needs torch 2.7 + coremltools) and
`xcrun coremlcompiler compile`.

**Fast mode (fallback):**
- Motion: coarse-to-fine block matching on a 6-level luma pyramid (half res down to ~30 px), symmetric
  around the midpoint, ±2 px refinement per level, 3×3 median per level. Covers ~250 px of motion per frame pair.
- Blend: each pixel is fetched half-way back into the earlier frame and half-way forward into the later one.
  Where "no motion" matches better (HUD, subtitles, occlusions) the still blend wins, so overlays stay sharp.
- Pacing: a new real frame is held one signal frame; its slot shows the generated frame. Exact repeats
  are skipped (no GPU work). Generation runs only when the game is clearly below the signal rate.
- Repeat detection ignores capture noise: repeats change ~1% of sample points, real new frames ~55%,
  the cut-off is 2.5%.

## Frame pacing (M3 Max, full screen, game at 30 fps)

Frames are shown by a display link on an exact refresh rhythm, each in a time slot after its game frame
arrived, with a delay that tunes itself to how long frames take to be ready.

| Mode | Shown | Even (±2 ms) | AI |
|---|---|---|---|
| 60 fps | 60 fps, 50% generated | 100% at 16.7 ms | RIFE 768×512, ~11–13 ms per game frame |
| 120 fps | 120 fps, 75% generated | 99–100% at 8.3 ms | one RIFE run per game frame; ¼ and ¾ frames reuse its motion |

Known limit of 120 fps mode: on very fast camera turns, the ¼ and ¾ frames (which reuse the halfway
motion) can show doubled or bent thin objects such as poles; a separate AI run per frame fixes that but
is too slow on one GPU today. 60 fps mode does not have this extra error. HUD text on see-through boxes is
kept in place in generated frames.

Play in full screen: a window adds ~17 ms of macOS compositing. The capture card adds ~38 ms before
Lucent receives a frame.

## Measured (M3 Max, UGREEN 25773, GTA 6 at 30 fps, 1080p60 → 2560×1440, V-Sync on)

| | Frame gen off | Fast frame gen | AI frame gen (RIFE) |
|---|---|---|---|
| Unique frames shown | 30 fps | 60 fps | 60 fps (always 2× the game's rate) |
| Generation cost | – | ~3.5 ms GPU | ~10 ms (Core ML, GPU) |
| Capture → screen | ~46 ms | ~64 ms | ~58–66 ms |
| Fast camera swings | – | breaks up (patchy smears) | holds together |

RIFE was chosen over its 1024×640 version (16 ms, too slow for 60 Hz) and the Neural Engine (37 ms; its
warp op falls back). Tested on 20+ GTA 6 frame pairs including fast camera motion.

Latency runs from the card's driver timestamp to on screen; the card's own HDMI→USB delay comes before that.

## Design notes

- Zero-copy: capture buffers are wrapped as Metal textures, never copied on the CPU.
- Capture never waits on the display: frames go to a one-slot mailbox; the render thread draws the newest.
- No drawing while the window is hidden.
- The capture device stays locked while the session starts, otherwise AVFoundation drops the card to 20 fps.
- Developer aids: `open --env LUCENT_STATS_LOG=/path Lucent.app` appends stats to a file;
  with `LUCENT_DUMP_DIR=/dir`, Save Picture also writes the next generated frame and its two real neighbours,
  and `LUCENT_DUMP_EVERY=<seconds>` does that periodically (up to 40 samples).
- A capture card that stops streaming (HDMI dropped, cable moved) is reopened every 4 s until frames return.

## Limits

- SDR only (HDR sources are shown as SDR).
- Frame generation needs repeated frames, so it works with capture cards. Window capture
  (ScreenCaptureKit) only delivers changed frames, so there it stays idle.
- AI mode: text that appears between two frames (new subtitles) shows half-faded in the generated frame.
  Very fast motion is blurred rather than broken, but isn't perfect.
- Fast mode: motion beyond ~250 px per frame pair, and things appearing from behind objects, break up.
- `LUCENT_DUMP_EVERY` sampling writes PNGs on a GPU callback thread and causes hitches; developer use only.
- 120 fps mode: the ¼ and ¾ frames reuse the halfway motion, so fast arcs (a running character's
  hands, very fast camera turns) can look slightly soft or doubled. 60 fps mode is not affected.
- Adds one signal frame (~17 ms) of delay while generating: great for story games, turn it off (G) for competitive play.

## Next

1. 120 fps mode: extra AI runs only when motion is large (fixes the soft fast arcs)
2. HDR (PQ/HLG) passthrough
3. Recording

## License

MIT, see [LICENSE](LICENSE). The bundled RIFE model is MIT too, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
