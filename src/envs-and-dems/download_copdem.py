import sys
from pathlib import Path

from pmaputils.preprocessing.dem import make_mosaic
from pmaputils.preprocessing.input_files import InputFileError

ON_JUPITER = Path("/e/project1/gwturb").is_dir()
BASE = Path("/e/project1/gwturb/binder5") if ON_JUPITER else Path("/work/bd0620/b309199")
TILE_DIR = f"{BASE}/mapy/data/dems/cop90m_tiles"
OUT_DIR = f"{BASE}/mapy/data/dems"

REGIONS = {
    "darwin_nest800": {"north": -45.0, "south": -58.0, "west": -80.0, "east": -60.0,
                       "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                       "out_tif": f"{OUT_DIR}/cop90m_nest800_3s.tif"},
    "sam": {"north": -33.0, "south": -71.0, "west": -115.0, "east": -20.5,
            "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
            "out_tif": f"{OUT_DIR}/cop90m_sam_33-71S_115-20W_9s.tif"},
    "janmayen": {"north": 74.0, "south": 67.0, "west": -20.5, "east": -0.5,
                 "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                 "out_tif": f"{OUT_DIR}/cop90m_janmayen_3s.tif"},
    "janmayen_bb": {"north": 78.2, "south": 62.9, "west": -38.4, "east": 21.4,
                    "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
                    "out_tif": f"{OUT_DIR}/cop90m_janmayen_bb_9s.tif"},
    "iceland_bb": {"north": 73.0, "south": 51.0, "west": -45.0, "east": 20.0,
                   "out_res_arcsec": 9.0, "tile_dir": TILE_DIR,
                   "out_tif": f"{OUT_DIR}/cop90m_iceland_bb_9s.tif"},
    "iceland_bb_3s": {"north": 70.0, "south": 53.0, "west": -33.0, "east": 9.0,
                      "out_res_arcsec": 3.0, "tile_dir": TILE_DIR,
                      "out_tif": f"{OUT_DIR}/cop90m_iceland_bb_3s.tif"},
    "icenatl_3s": {"north": 70.0, "south": 56.5, "west": -36.5, "east": 18.0, "out_res_arcsec": 3.0,
                   "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_icenatl_3s.tif"},
    "norway_3s": {"north": 67.0, "south": 55.5, "west": -4.5, "east": 20.5, "out_res_arcsec": 3.0,
                  "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_norway_3s.tif"},
    "svalbard_6s": {"north": 84.5, "south": 63.0, "west": -30.0, "east": 50.0, "out_res_arcsec": 6.0,
                    "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_svalbard_6s.tif"},
    "kiruna_6s": {"north": 75.5, "south": 60.5, "west": -11.0, "east": 36.5, "out_res_arcsec": 6.0,
                  "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_kiruna_6s.tif"},
    "wg10_6s": {"north": 78.0, "south": 56.0, "west": -32.0, "east": 37.0, "out_res_arcsec": 6.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_wg10_6s.tif"},
    "alps_3s": {"north": 58.0, "south": 38.0, "west": -5.0, "east": 31.0, "out_res_arcsec": 3.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_alps_3s.tif"},
    "italy_3s": {"north": 52.0, "south": 34.0, "west": 0.0, "east": 26.0, "out_res_arcsec": 3.0,
                 "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_italy_3s.tif"},
    "greenland_6s": {"north": 80.0, "south": 61.0, "west": -62.0, "east": 26.0, "out_res_arcsec": 6.0,
                     "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_greenland_6s.tif"},
    "wg14_6s": {"north": 82.5, "south": 60.0, "west": -63.0, "east": 44.0, "out_res_arcsec": 6.0,
                "tile_dir": TILE_DIR, "out_tif": f"{OUT_DIR}/cop90m_wg14_6s.tif"},
}


def main():
    """Download the tiles of the region named on the command line and merge them into one GeoTIFF."""
    if len(sys.argv) != 2 or sys.argv[1] not in REGIONS:
        raise SystemExit(f"usage: download_copdem.py REGION\nregions: {', '.join(REGIONS)}")
    cfg = REGIONS[sys.argv[1]]
    try:
        make_mosaic(cfg["north"], cfg["south"], cfg["west"], cfg["east"], cfg["tile_dir"], cfg["out_tif"],
                    cfg["out_res_arcsec"])
    except InputFileError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
