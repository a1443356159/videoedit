"""GPU integration check for Self Forcing. This tests data flow, not visual quality."""

import json
import tempfile
from pathlib import Path

import numpy as np

from videoedit.adapters.wan import Wan
from videoedit.director import Session
from videoedit.director.background import guide_from_history
from videoedit.director.session import read


def check(root):
    prompt = "A continuous camera pan to the right along a sunlit stone wall."
    task = {"prompt": prompt, "seed": 7181, "blocks": 3, "fps": 16}
    video = Session(root, task, Wan(prompt))
    video.render("raw", 3)
    video.render("replay", 3, "raw", 2)
    for b in (2, 3):
        np.testing.assert_array_equal(video.rgb("raw", b), video.rgb("replay", b))
        np.testing.assert_array_equal(video.latent("raw", b), video.latent("replay", b))

    def guide(b, s, rgb, z):
        if b != 2:
            return None
        # Exercise a known out-of-view strip with a synthetic sampling map.
        # A director would estimate geometry from the shot.
        y, x = np.indices(rgb.shape[1:3], dtype=np.float32)
        target = rgb.copy()
        for i, frame in enumerate(rgb):
            xy = np.stack([x + i + 1, y], axis=-1)
            target[i], known = guide_from_history(
                video, "guided", b, frame, [(1, -1, xy, 1)], control=0.6, sigma=6
            )
            assert np.count_nonzero(known == 0) == len(y) * (i + 1)
            np.testing.assert_array_equal(target[i][known == 0], frame[known == 0])
        return target

    video.render("guided", 3, "raw", 2, guide, steps=(2,))
    edited = read(root / "guided/b0002/trace.json")
    following = read(root / "guided/b0003/trace.json")
    assert edited["edits"][0]["rgb_mae"] > 0
    assert following["history"][-1] == edited["latent"]
    assert not following["edits"]
    assert following["latent"] != read(root / "raw/b0003/trace.json")["latent"]
    video.finish("guided")
    assert (root / "final.mp4").stat().st_size > 0
    return {
        "replay_equal": True,
        "hook_unseen_unchanged": True,
        "writeback_rgb_mae": edited["edits"][0]["rgb_mae"],
        "next_block_uses_edit": True,
        "export": True,
    }


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp)), indent=2))
