"""Re-encode all preview clips to browser-safe H.264 + faststart.

The original previews were accidentally written as MPEG-4 Part 2 (mp4v),
which browsers handle inconsistently (scrub works, play stalls). The
portable imageio-ffmpeg has a real libx264 — use it.
"""
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from visual_sql.federated import make_preview  # noqa: E402

RUNS = os.path.join(os.path.dirname(__file__), "..", "..", "data", "runs")


def main():
    previews = sorted(glob.glob(os.path.join(RUNS, "*.preview.mp4")))
    print(f"{len(previews)} previews to re-encode", flush=True)
    ok = fail = 0
    for i, p in enumerate(previews, 1):
        tmp = p + ".tmp.mp4"
        try:
            make_preview(p, tmp)
            # verify h264 landed, then swap
            out = subprocess.run(
                [_ff(), "-hide_banner", "-i", tmp],
                capture_output=True, text=True).stderr
            if "h264" not in out:
                raise RuntimeError("re-encode did not produce h264")
            os.replace(tmp, p)
            ok += 1
        except Exception as e:
            fail += 1
            if os.path.exists(tmp):
                os.remove(tmp)
            print(f"[{i}/{len(previews)}] {os.path.basename(p)} FAILED: {e}",
                  flush=True)
        if i % 8 == 0:
            print(f"[{i}/{len(previews)}] re-encoded {ok} ok, {fail} failed",
                  flush=True)
    print(f"done: {ok} ok, {fail} failed", flush=True)


def _ff():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


if __name__ == "__main__":
    main()
