# Put your GIFs here

Two files, named exactly:

| File | Shown when |
|---|---|
| `chill.gif` | no drop is playing |
| `rave.gif`  | a drop is playing or predicted |

They are not included in this repository. The pair the project was built around
are anime clips from Tenor whose copyright belongs to their creators, and this
repository is released under the Unlicense — dedicating someone else's work to
the public domain is not something the author can do. Bring your own.

## What works well

* **Any size.** Both are scaled by `--scale` and letterboxed onto a shared
  canvas, so they need not match each other's aspect ratio.
* **Similar dimensions between the two**, so the switch does not jump.
* **Seamless loops.** Each clip plays on its own cumulative-delay timeline at
  the file's real frame rate, and restarts from frame 0 on a state change.
* **Modest resolution.** The originals were 374×498 and are upscaled 2× by
  default. Memory is `width × height × 3 bytes × frames`, held decoded: at 2×
  the original pair used ~680 MiB. Check yours with:

      python anime_rave_dancer_gui.py --selftest --scale 2

  That prints frame counts, timeline lengths and the resident total without
  opening a window or touching audio.

Frame delays of 0 or 10 ms are clamped to 100 ms, matching what browsers and
media players do with GIFs that ask to run "as fast as possible".
