Copies of test fixtures the simulation seeds its home with (reachaq.simulation.sim_home), packaged so a wheel install can simulate.
`tests/simulation_data_test.py` keeps them identical to `tests/motor_config.yaml`,
`tests/move_config.yaml` and `tests/inference/4mm_6r_8c_4x`; change both together.
`source_videos.txt` lists the calibration's videos by name only: the simulation
writes them as empty files.
