import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from scene_contract import Scene, FUEL_BARE  # noqa: E402
from hazards.flood import flood_depth  # noqa: E402
from hazards.evac import routes  # noqa: E402
from make_scene import scaled_mpp  # noqa: E402


def _tiny_scene():
    h, w = 40, 40
    bare = np.full((h, w), 2.0, np.float32)
    bare[0, :] = 0.0  # low edge lets water enter from top border
    bldg = np.zeros((h, w), np.uint8)
    bldg[10:18, 10:18] = 1  # 64 px >= 40 px building threshold
    bldg[24:32, 22:30] = 1  # 64 px
    road = np.zeros((h, w), np.uint8)
    road[:, 20] = 1  # vertical road connecting both buildings to the scene edges
    return Scene(height=bare.copy() + bldg * 8.0, bare_earth=bare, building=bldg, road=road,
                 fuel=np.full((h, w), FUEL_BARE, np.uint8), mpp=0.5, meta={"metric": True})


def test_scene_check_and_flood_and_evac():
    sc = _tiny_scene()
    assert sc.check() == []
    depth, _ = flood_depth(sc, 0.6)
    assert depth[0, 5] > 0.5 and depth[20, 5] == 0.0
    stats, out = routes(sc, 0.0)
    assert stats["buildings"] == 2 and len(out) == 2 and stats["unreachable"] == 0


def test_resized_2048_extent():
    mpp = scaled_mpp(orig_w=2048, scene_w=1024, mpp=0.3)
    assert mpp == 0.6
    assert np.isclose(1024 * mpp, 2048 * 0.3)
