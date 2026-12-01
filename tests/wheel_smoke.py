"""Start reachAQ from an installed wheel, headless and simulated, then stop.

    python -I tests/wheel_smoke.py SIM_HOME

Run with the interpreter of an environment that has reachaq installed from a
wheel, from outside any checkout (`-I` keeps this file's folder and the
working directory off sys.path). It fails unless reachaq is imported from
that environment's site-packages, and unless the app gets as far as running
capture on the simulated rig: AppModel builds the hardware model, which
reads the pellet firmware policy, and the simulation seeds its home from
package data. At the end every reachaq module imported, and every portion
of a reachaq namespace package, must also be in site-packages, so nothing
was taken from a checkout. Used by tests/wheel_install_test.py and the
release-mode rig trial (planning.md, 2026-12-01).
"""

import sys
import sysconfig
import time
from pathlib import Path


def main(home: Path) -> int:
    from multiprocessing import set_start_method
    set_start_method("spawn")

    import reachaq.app.model.app_model as app_model_module
    purelib = Path(sysconfig.get_paths()["purelib"]).resolve()
    module_file = Path(app_model_module.__file__).resolve()
    if purelib not in module_file.parents:
        print(f"reachaq is imported from {module_file}, not {purelib}", file=sys.stderr)
        return 2
    print(f"reachaq from {module_file.parent}")

    from reachaq.app.args import make_reachaq_parser
    from reachaq.app.model.app_model_status import AppModelStatus
    from reachaq.simulation.sim_home import prepare_simulation

    args = make_reachaq_parser(default_start_mode=AppModelStatus.RUNNING).parse_args(
        ["--simulate", "--sim-home", str(home)])
    simulation = prepare_simulation(args)

    import logging
    from reachaq.core.logging import setup_logging, stop_multiproc_logging
    setup_logging(logger_level=logging.INFO, time_precision=6, multiprocess_enabled=True)

    from reachaq.behavior import BehaviorAlgorithm
    from reachaq.core.event.event_manager import EventManager
    from reachaq.app.model.app_model import AppModel
    from reachaq.app.model.helpers import get_config_location
    from reachaq.app.model.user_preferences import UserPreferences

    preferences = UserPreferences(settings_file_path=args.preferences_file)
    app = AppModel(preferences, calib_dir=simulation.calib_dir)
    try:
        app.load_configuration(get_config_location(preferences, args.configuration))
        if app.nidaq_plan_error:
            print(f"NI-DAQ plan error: {app.nidaq_plan_error}", file=sys.stderr)
            return 3
        if not app.capture_start(target_status=AppModelStatus.RUNNING):
            print("capture_start refused", file=sys.stderr)
            return 4
        app.on_activated()
        time.sleep(5.0)
        print(f"capture running; recording blockers: {app.recording_blockers}")
    finally:
        app.capture_stop(force=True)
        app.on_close()
        BehaviorAlgorithm.close_algorithm_handler()
        EventManager.try_close_default()
        stop_multiproc_logging()
    outside = sorted(
        f"{name}: {location}"
        for name, module in list(sys.modules.items()) if name.split(".")[0] == "reachaq"
        for location in [getattr(module, "__file__", None), *getattr(module, "__path__", [])]
        if location and purelib not in Path(location).resolve().parents)
    if outside:
        print("reachaq modules from outside site-packages:\n  " + "\n  ".join(outside),
              file=sys.stderr)
        return 5
    print("WHEEL SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
