"""HY_1021's ten-row course; legacy HY/NP3O terrains are not modified.

Rows 0..6 reproduce the seven-row recipe at the SAME row-local difficulty.
Rows 7..9 contain exact 23/25/27 cm stairs (not a range whose endpoint is
never sampled), plus progressively harder platforms, slopes and depressions.
"""
import copy

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass
from .base_env_cfg import _level_aware_terrain, _box

LEVELS = 10
STAIR_HEIGHTS = (.23, .25, .27)
STAIR_TREADS = (.30, .33, .36)
PLATFORM_HEIGHTS = (.35, .40, .45)
SLOPE_DEGREES = (20., 25., 30.)
BANK_DEGREES = (12., 15., 18.)
PIT_DEPTHS = (.15, .225, .30)
TRENCH_WIDTHS = (.20, .35, .50)


def difficulty_row(difficulty):
    value = np.clip(float(difficulty), 0., np.nextafter(1., 0.)) * LEVELS
    row = min(int(value), LEVELS - 1)
    return row, value - row


def depression_heights(size, stage, depths=PIT_DEPTHS, widths=TRENCH_WIDTHS):
    """Real negative terrain; central 2.5 m square and borders stay flat."""
    nx, ny = (int(round(s / .1)) + 1 for s in size)
    x, y = np.meshgrid(np.linspace(0., size[0], nx), np.linspace(0., size[1], ny), indexing="ij")
    h = np.zeros_like(x)
    cx, cy = np.asarray(size) / 2.
    radius = (.50, .65, .80)[stage]
    for px, py in ((cx-2.5, cy), (cx+2.5, cy), (cx, cy-2.5), (cx, cy+2.5)):
        r = np.hypot(x-px, y-py) / radius
        bowl = -.5 * depths[stage] * (1. + np.cos(np.pi * np.minimum(r, 1.)))
        h = np.minimum(h, bowl)
    # Separate trenches, away from the spawn patch. No plane is added below h=0.
    width = widths[stage]
    for px, py in ((1.5, 1.8), (size[0]-1.5, size[1]-1.8)):
        mask = (np.abs(x-px) <= width/2.+1e-8) & (np.abs(y-py) <= .8)
        h[mask] = -depths[stage]
    return h


def bank_heights(size, stage, angles=BANK_DEGREES):
    nx, ny = (int(round(s / .1)) + 1 for s in size)
    x, y = np.meshgrid(np.linspace(0., size[0], nx), np.linspace(0., size[1], ny), indexing="ij")
    # Flat center for random-yaw resets, smooth entry into transverse tilt.
    entry = np.clip((np.abs(x-size[0]/2.)-1.25)/.75, 0., 1.)
    border = np.minimum(np.minimum(x, size[0]-x), np.minimum(y, size[1]-y))
    border = np.clip(border/.6, 0., 1.)
    return np.tan(np.deg2rad(angles[stage])) * (y-size[1]/2.) * entry * border


def height_mesh(heights):
    # 1 mm vertical quantization preserves pit depths and 30 degree slopes.
    v, f = convert_height_field_to_mesh(np.rint(heights/.001).astype(np.int16), .1, .001, .75)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def course_terrain(difficulty, cfg):
    row, eta = difficulty_row(difficulty)
    if row <= 6:
        # The original wrapper assumes 7 rows. Re-map, do not stretch its
        # platform threshold to all rows >=6 or compress the old easy stairs.
        return _level_aware_terrain((row+eta)/7., cfg)
    stage = row - 7
    base = copy.deepcopy(cfg.base_terrain)
    base.size = cfg.size
    if cfg.course_kind == "stairs":
        base.step_height_range = (cfg.stair_heights[stage],) * 2
        base.step_width = cfg.stair_treads[stage]
        return base.function(1., base)
    if cfg.course_kind == "platform":
        sx, sy = cfg.size
        h = cfg.platform_heights[stage]
        floor = _box((sx, sy, .1), (sx/2., sy/2., -.05))
        platform = _box((2., sy, h), (4., sy/2., h/2.))
        return [floor, platform], np.asarray((1., sy/2., 0.), dtype=np.float32)
    if cfg.course_kind == "slope":
        base.slope_range = (np.tan(np.deg2rad(cfg.slope_degrees[stage])),) * 2
        return base.function(1., base)
    if cfg.course_kind in ("pits", "bank"):
        heights = (depression_heights(cfg.size, stage, cfg.pit_depths, cfg.trench_widths)
                   if cfg.course_kind == "pits" else bank_heights(cfg.size, stage, cfg.bank_degrees))
        return [height_mesh(heights)], np.asarray((cfg.size[0]/2., cfg.size[1]/2., 0.), dtype=np.float32)
    raise ValueError(f"Unknown HY_1021 terrain kind {cfg.course_kind}")


@configclass
class HY1021CourseTerrainCfg(SubTerrainBaseCfg):
    function = course_terrain
    base_terrain: object = None
    course_kind: str = "stairs"
    # Persist the high-row dimensions in each training run's params/env.yaml.
    stair_heights: tuple[float, float, float] = STAIR_HEIGHTS
    stair_treads: tuple[float, float, float] = STAIR_TREADS
    platform_heights: tuple[float, float, float] = PLATFORM_HEIGHTS
    slope_degrees: tuple[float, float, float] = SLOPE_DEGREES
    bank_degrees: tuple[float, float, float] = BANK_DEGREES
    pit_depths: tuple[float, float, float] = PIT_DEPTHS
    trench_widths: tuple[float, float, float] = TRENCH_WIDTHS


def configure_course(generator):
    kinds = {"pyramid_stairs": "stairs", "pyramid_stairs_inv": "stairs",
             "boxes": "platform", "random_rough": "pits",
             "hf_pyramid_slope": "slope", "hf_pyramid_slope_inv": "bank"}
    generator.num_rows = LEVELS
    generator.difficulty_range = (0., 1.)
    for name, old in list(generator.sub_terrains.items()):
        if name == "flat":
            continue
        if name not in kinds or old.base_terrain is None:
            raise ValueError(f"Unexpected inherited HY terrain {name}")
        generator.sub_terrains[name] = HY1021CourseTerrainCfg(
            proportion=old.proportion, base_terrain=copy.deepcopy(old.base_terrain),
            course_kind=kinds[name], size=generator.size)
