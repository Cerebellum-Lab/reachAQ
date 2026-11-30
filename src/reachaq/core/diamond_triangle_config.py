import dataclasses
import itertools
import math
import os
from pathlib import Path
from typing import ClassVar, Optional

import yaml
from typing_extensions import Self

from reachaq.core import Offset3DTuple
from reachaq.core.config_directory import DEFAULT_CONFIG_DIR
from reachaq.core.logging import get_verbose_logger


logger = get_verbose_logger(__name__)


DEFAULT_DIAMOND_TRIANGLE_CONFIG_PATH = Path(
    os.getenv("REACHAQ_DIAMOND_TRIANGLE_CONFIG", DEFAULT_CONFIG_DIR / "diamond_triangle_offset.yaml")
).expanduser()

_offset_nans = Offset3DTuple(math.nan, math.nan, math.nan)


@dataclasses.dataclass
class DiamondTriangleOffsetConfig:

    used_position: Offset3DTuple  # motor coordinate used
    measured_offset: Offset3DTuple  # inference coordinate offset between diamond and triangle (diamond - triangle)

    raw_diamond_coord: Offset3DTuple = _offset_nans  # output from triangulate_3d
    diamond_coord: Offset3DTuple = _offset_nans  # inference diamond coordinate, output from reorient_and_center

    version: Optional[int] = None
    current_config_version: ClassVar[int] = 2  # NB: bump me when need to

    # The id of the format-2 3D calibration this was measured against; None for a legacy
    # calibration, which has none. A different active calibration makes this stale.
    calibration_id: Optional[str] = None

    # "motor" when raw_diamond_coord is in the motor frame of a format-3 calibration's N-camera
    # 3D; None for one measured in a left-right pair frame (legacy, format 2, or format 3 before
    # its 3D moved to the motor frame), which a format-3 calibration takes as stale.
    frame: Optional[str] = None

    DEFAULT_CONFIG_PATH: ClassVar = DEFAULT_DIAMOND_TRIANGLE_CONFIG_PATH

    # 3 coordinate systems,
    # but each has some axis direction difference (when one increases, the other decreases)
    flips_inference_motor: ClassVar[Offset3DTuple] = Offset3DTuple(1, -1, -1)
    flips_inference_diamond: ClassVar[Offset3DTuple] = Offset3DTuple(1, 1, 1)
    # we also want inference diamond flips equals (1, 1, 1), given inference == diamond

    # defining flips between motor and diamond with flips between motor and inference * flips between inference and diamond:
    flips_motor_diamond: ClassVar[Offset3DTuple] = flips_inference_diamond * flips_inference_motor  # Offset3DTuple(1, -1, -1)
    # assert flips_inference_diamond * flips_inference_motor == flips_motor_diamond

    # custom init to ensure kwarg only :
    def __init__(
        self,
        *,
        used_position: Offset3DTuple,
        measured_offset: Offset3DTuple,
        diamond_coord: Offset3DTuple = _offset_nans,
        raw_diamond_coord: Offset3DTuple = _offset_nans,
        version: Optional[int] = None,
        calibration_id: Optional[str] = None,
        frame: Optional[str] = None,
    ):
        super().__init__()
        self.used_position = used_position
        self.measured_offset = measured_offset
        self.diamond_coord = diamond_coord
        self.raw_diamond_coord = raw_diamond_coord
        self.version = version
        self.calibration_id = calibration_id
        self.frame = frame

    @property
    def fully_valid(self):
        return self.version == self.current_config_version and all(map(math.isfinite,
            itertools.chain(
                self.used_position,
                self.measured_offset,
                self.diamond_coord,
                self.raw_diamond_coord,
            )))

    @classmethod
    def load_config(cls, cfg_path: Optional[Path]) -> Optional[Self]:
        if cfg_path is None:
            logger.notice("No diamond-triangle offset config path provided")
        else:
            if not cfg_path.expanduser().is_file():
                logger.warning("Diamond triangle config %r not a file", cfg_path.as_posix())
            else:
                logger.verbose("Loading diamond-triangle file %r", cfg_path.as_posix())
                cfg = DiamondTriangleOffsetConfig.from_file(cfg_path)
                if not all(math.isfinite(c) for c in cfg.diamond_coord):
                    logger.warning("Diamond coordinate undefined or not finite in config %r",
                                   cfg_path.as_posix())
                return cfg
        return None

    @classmethod
    def from_file(cls, path: Path) -> Self:
        with path.expanduser().open() as fh:
            dct = yaml.safe_load(fh)
        if dct is None:
            # in case of empty file
            return cls(used_position=_offset_nans, measured_offset=_offset_nans, version=cls.current_config_version)
        values = {}
        for k, v in dct.items():
            if k == "version":
                values[k] = v
            elif k in ("calibration_id", "frame"):
                values[k] = None if v is None else str(v)
            else:
                values[k] = Offset3DTuple(v)
        return cls(**values)

    def to_file(self, path: Path):
        d = dataclasses.asdict(self)
        if d["calibration_id"] is None:
            # A legacy calibration's DCS is saved exactly as before the id existed.
            del d["calibration_id"]
        if d["frame"] is None:
            del d["frame"]
        for k, v in d.items():
            if k not in ("version", "calibration_id", "frame"):
                d[k] = list(v)  # getting yaml type error with Offset3D not natively supported by yaml
        with path.expanduser().open("w") as fh:
            yaml.safe_dump(d, fh)

    def inference_to_motor(self, inference_xyz: Offset3DTuple) -> Offset3DTuple:
        """Transform an inference coordinate to motor corresponding coordinate,
        relatively to the diamond-triangle known position & relative offset"""
        # only used by tests
        assert isinstance(inference_xyz, Offset3DTuple), inference_xyz
        return self.flips_inference_motor * (
            self.flips_inference_diamond * self.measured_offset - inference_xyz
        ) + self.used_position

    def motor_to_inference(self, motor_xyz: Offset3DTuple) -> Offset3DTuple:
        # only used by tests
        assert isinstance(motor_xyz, Offset3DTuple), motor_xyz
        # return self.flips_inference_motor * (motor_xyz - self.used_position) - self.flips_inference_diamond * self.measured_offset
        return (
            self.flips_inference_diamond * self.measured_offset
            - self.flips_inference_motor * (motor_xyz - self.used_position)
        )

    def motor_to_diamond(self, motor_xyz: Offset3DTuple) -> Offset3DTuple:
        """Transform the motor coordinate to corresponding triangle coordinate in DCS"""
        assert isinstance(motor_xyz, Offset3DTuple), motor_xyz
        return (
            self.flips_motor_diamond * (motor_xyz - self.used_position)
            + self.measured_offset
        )

    def diamond_to_motor(self, diamond_xyz: Offset3DTuple) -> Offset3DTuple:
        """Transform the triangle coordinate from DCS to corresponding motor coordinates"""
        assert isinstance(diamond_xyz, Offset3DTuple), diamond_xyz
        return self.used_position + self.flips_motor_diamond * (
            diamond_xyz - self.measured_offset
        )

    def inference_to_diamond(self, inference_xyz: Offset3DTuple) -> Offset3DTuple:
        assert isinstance(inference_xyz, Offset3DTuple), inference_xyz
        return self.motor_to_diamond(self.inference_to_motor(inference_xyz))
        # return self.flips_inference_diamond * inference_xyz

    def diamond_to_inference(self, diamond_xyz: Offset3DTuple) -> Offset3DTuple:
        assert isinstance(diamond_xyz, Offset3DTuple), diamond_xyz
        return self.motor_to_inference(self.diamond_to_motor(diamond_xyz))
        # return self.flips_inference_diamond * diamond_xyz
