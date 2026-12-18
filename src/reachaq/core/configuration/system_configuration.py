from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, ClassVar, TextIO, Type, Any, Callable
from uuid import uuid4
from typing_extensions import Self
import yaml

from reachaq.core.config_directory import DEFAULT_CONFIG_DIR
from reachaq.core.logging import get_verbose_logger
from . import GenericSafeLoader, SystemConfigurationLoader, SystemConfigurationDumper
from .watchdog_config import WatchdogConfig
from .. import make_camelize_representer, make_decamelize_constructor
from .behavior_configuration import BehaviorConfiguration, add_behavior_configuration_representers, \
    add_behavior_configuration_constructors
from .camera_configuration import CameraConfiguration, CameraId
from .hardware_configuration import HardwareConfiguration, hardware_configuration_representer
from .inference_configuration import InferenceConfiguration
from .laser_configuration import LaserChannelConfiguration, LaserSystemConfiguration
from .nidaq_port_configuration import NidaqPortConfiguration
from .nidaq_stream_configuration import NidaqSignalChannelConfiguration, NidaqSignalStreamConfiguration, \
    nidaq_stream_configuration_representer
from .persistence_configuration import PersistenceConfiguration

logger = get_verbose_logger(__name__)


def _write_atomically(path: Path, content: Union[str, bytes],
                      validate: Optional[Callable[[Path], Any]] = None) -> None:
    """Write `content` to `path` so that a failure part way leaves the previous file whole.

    The steps of app.model.atomic_session_io.atomic_publish_file, which core
    does not import: a temporary file beside the target, fsync, an optional
    check of what was written, os.replace, then fsync of the directory.
    """
    staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with staged.open("wb" if isinstance(content, bytes) else "w") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        if validate is not None:
            validate(staged)
        try:
            # Keep the replaced file's permissions; a new file would take the umask's.
            os.chmod(staged, path.stat().st_mode & 0o7777)
        except FileNotFoundError:
            pass
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        except OSError:
            pass  # some file systems refuse a directory fsync; the replace has happened
        finally:
            os.close(descriptor)

#


@dataclass
class SystemConfiguration:
    """
    The user-visible and editable elements of the system configuration are evolving.  This class is largely intended
    manage transitions and maintain a consistent interface to applications.
    """

    DEFAULT_CONFIG_DIR: ClassVar[Path] = DEFAULT_CONFIG_DIR  # caller/user must expanduser() on it
    DEFAULT_NAME: ClassVar[str] = "system_configuration"

    DEFAULT_PATH: ClassVar[Path] = DEFAULT_CONFIG_DIR.joinpath(f"{DEFAULT_NAME}.yaml")  # caller/user must expanduser() on it

    version: int = 60
    # Versions load_yaml still reads; their missing fields take their defaults. 59 has no
    # camera_order or camera nicknames.
    READABLE_VERSIONS: ClassVar[Tuple[int, ...]] = (59, 60)

    cameras: List[CameraConfiguration] = field(default_factory=list)
    # The cameras left to right as seen from behind the mount (camera_order.camera_key: serial,
    # or slot<n>), confirmed by the operator; camera<i> is the i-th. Empty: not confirmed yet.
    camera_order: List[str] = field(default_factory=list)
    hardware: HardwareConfiguration = field(default_factory=HardwareConfiguration)
    inference: InferenceConfiguration = field(default_factory=InferenceConfiguration)
    laser: LaserSystemConfiguration = field(default_factory=LaserSystemConfiguration)
    nidaq_ports: NidaqPortConfiguration = field(default_factory=NidaqPortConfiguration)
    nidaq_stream: NidaqSignalStreamConfiguration = field(default_factory=NidaqSignalStreamConfiguration)
    behavior: BehaviorConfiguration = field(default_factory=BehaviorConfiguration)
    persistence: PersistenceConfiguration = field(default_factory=PersistenceConfiguration)
    watchdog: WatchdogConfig = field(default_factory=WatchdogConfig)

    _camera_map = None  # do not include in fields

    def __post_init__(self):
        self._camera_map = {}

    @classmethod
    def load_yaml(cls: Type[Self], data: TextIO, *, file_path: Optional[Path] = None) -> Self:
        raw_content: Dict[str, Any] = yaml.load(data, GenericSafeLoader)
        data.seek(0)
        version = raw_content.get("version", 0)
        if version not in SystemConfiguration.READABLE_VERSIONS:
            raise ValueError(
                f"Unsupported system configuration version {version}; "
                f"reachAQ requires version {SystemConfiguration.version}"
            )
        loaded = yaml.load(data, SystemConfigurationLoader)
        # An older version is read as the current one; saving writes the current version.
        loaded.version = SystemConfiguration.version
        return loaded

    @classmethod
    def backup_path(cls, path: Union[Path, str]) -> Path:
        """Where load_yaml_file(save_backup=True) keeps a copy of the last file that loaded."""
        path = Path(path)
        return path.with_name(f"{path.name}.bak")

    @classmethod
    def load_yaml_file(cls: Type[Self], path: Union[Path, str], *, save_backup: bool = False) -> Self:
        """Load `path`. With save_backup, a copy of the file is kept at backup_path(path)
        once it has loaded; a file that fails to load leaves the last copy alone."""
        path: Path = Path(path)
        logger.debug("loading configuration from %r", path)
        with path.open() as fh:
            loaded = cls.load_yaml(fh, file_path=path if save_backup else None)
        if save_backup:
            backup = cls.backup_path(path)
            try:
                _write_atomically(backup, path.read_bytes())
            except OSError as err:
                # The configuration has loaded; a missing backup is not a reason to refuse it.
                logger.warning("could not keep a backup of %s at %s: %s", path, backup, err)
        return loaded

    @classmethod
    def make_default_yaml_config_path(cls, dir_path: Path) -> Path:
        return dir_path.joinpath(f"{SystemConfiguration.DEFAULT_NAME}.yaml")

    @classmethod
    def load_default(cls: Type[Self], location: Union[str, Path], *, save_backup: bool = False) -> Optional[Self]:
        path = cls.make_default_yaml_config_path(Path(location))
        if path.is_file():
            return cls.load_yaml_file(path, save_backup=save_backup)
        logger.debug("cannot load default from %s ; not a file", path)
        return None

    def save_default(self, dir_path: Union[Path, str]):
        path = self.make_default_yaml_config_path(Path(dir_path))
        save_path: Path = path.with_suffix("")  # noqa
        self.save_file(save_path, as_yaml=True)

    def dump_yaml(self) -> str:
        return yaml.dump(self, Dumper=SystemConfigurationDumper,
                         # we sort/iter by dataclasses.fields() order in our representer function
                         sort_keys=False)

    def save_file(self, path: Union[Path, str], as_yaml: bool = False, as_json: bool = False):
        if not (as_json or as_yaml):
            raise ValueError("Missing one of as_json or as_yaml")
        path: Path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if as_json:
            p = path.with_suffix(".json")
            logger.notice("Writing to %r as json", p.as_posix())
            content = json.dumps(asdict(self))
            # dump before writing to file, to prevent empty file on dump issue
            _write_atomically(p, content)
        if as_yaml:
            p = path.with_suffix(".yaml")
            logger.notice("Writing to %r as yaml", p.as_posix())
            content = self.dump_yaml()
            # dump before writing to file, to prevent empty file on dump issue; written
            # beside it and checked to load before it replaces the file (audit B6-03)
            _write_atomically(p, content, validate=self.load_yaml_file)

    def get_camera(self, camera_id: CameraId) -> Optional[CameraConfiguration]:
        if len(self._camera_map) == 0 or camera_id not in self._camera_map:
            for camera in self.cameras:
                self._camera_map[camera.id] = camera

        return self._camera_map.get(camera_id, None)

#

system_configuration_representer = make_camelize_representer("!SystemConfiguration")

_tag_2_cls = dict(
    SystemConfiguration=SystemConfiguration,
    HardwareConfiguration=HardwareConfiguration,
    CameraConfiguration=CameraConfiguration,
    InferenceConfiguration=InferenceConfiguration,
    LaserChannelConfiguration=LaserChannelConfiguration,
    LaserSystemConfiguration=LaserSystemConfiguration,
    NidaqPortConfiguration=NidaqPortConfiguration,
    NidaqSignalChannelConfiguration=NidaqSignalChannelConfiguration,
    NidaqSignalStreamConfiguration=NidaqSignalStreamConfiguration,
    WatchdogConfig=WatchdogConfig,
    PersistenceConfiguration=PersistenceConfiguration,
)

def add_repr(_tag, _cls):
    SystemConfigurationDumper.add_representer(_cls, make_camelize_representer(f"!{_tag}"))


for tag, cls in _tag_2_cls.items():
    add_repr(tag, cls)

# In place of the one above: the same, but rehomeAfterCanFailure and the IO module's keys only when
# they are not the default.
SystemConfigurationDumper.add_representer(HardwareConfiguration, hardware_configuration_representer)
# And the stream's, which leaves out `usv` until a USV channel is set.
SystemConfigurationDumper.add_representer(NidaqSignalStreamConfiguration, nidaq_stream_configuration_representer)


add_behavior_configuration_representers(SystemConfigurationDumper)


for cls in SystemConfigurationLoader, :
    # SystemConfigurationSafeLoader:
    # no need also add on SystemConfigurationSafeLoader given it subclass SystemConfigurationLoader

    for tag, tag_cls in _tag_2_cls.items():
        cls.add_constructor(f"!{tag}", make_decamelize_constructor(tag_cls))

    add_behavior_configuration_constructors(cls)
