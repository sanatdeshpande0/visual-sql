"""Render missing preview clips for all extracted videos.

Re-downloads each raw EPIC MP4 (hard per-video timeout so a stalled
transfer can't hang the batch), transcodes a 3 fps 448px preview with
the portable ffmpeg from imageio-ffmpeg, then deletes the raw file and
any HF cache blob behind it. Resumable: skips videos with a preview.
"""
import glob
import multiprocessing as mp
import os
import subprocess

REPO = "awsaf49/epic_kitchens_100"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RUNS = os.path.join(ROOT, "data", "runs")
LOCAL_DIR = os.path.join(ROOT, "data", "epic-videos")
TIMEOUT_S = 600


def _download(filename, q):
    from huggingface_hub import hf_hub_download
    q.put(hf_hub_download(REPO, filename, repo_type="dataset",
                          local_dir=LOCAL_DIR, etag_timeout=30))


def fetch(vid):
    fn = f"{vid[:3]}/videos/{vid}.MP4"
    q = mp.Queue()
    p = mp.Process(target=_download, args=(fn, q))
    p.start()
    p.join(TIMEOUT_S)
    if p.is_alive():
        p.terminate()
        p.join(10)
        if p.is_alive():
            p.kill()
        raise TimeoutError(f"download exceeded {TIMEOUT_S}s")
    if p.exitcode != 0 or q.empty():
        raise RuntimeError(f"download failed (exit {p.exitcode})")
    return q.get()


def make_preview(ffmpeg, mp4, out):
    subprocess.run([ffmpeg, "-y", "-i", mp4, "-vf", "fps=3,scale=-2:448",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", out],
                   check=True, capture_output=True)


def delete_raw(mp4):
    blob = os.path.realpath(mp4)
    os.remove(mp4)
    if blob != mp4 and os.path.exists(blob):
        os.remove(blob)


def main():
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    dbs = sorted(glob.glob(os.path.join(RUNS, "*.worldv3.db")))
    vids = [os.path.basename(p).split(".")[0] for p in dbs]
    todo = [v for v in vids
            if not os.path.exists(os.path.join(RUNS, f"{v}.preview.mp4"))]
    print(f"{len(vids)} videos, {len(todo)} previews to render", flush=True)
    os.makedirs(LOCAL_DIR, exist_ok=True)
    ok = fail = 0
    for v in todo:
        try:
            mp4 = fetch(v)
            make_preview(ffmpeg, mp4, os.path.join(RUNS, f"{v}.preview.mp4"))
            delete_raw(mp4)
            ok += 1
            print(f"[{ok + fail}/{len(todo)}] {v} done", flush=True)
        except Exception as e:
            fail += 1
            print(f"[{ok + fail}/{len(todo)}] {v} FAILED: {e}", flush=True)
    print(f"done: {ok} ok, {fail} failed", flush=True)


if __name__ == "__main__":
    main()
