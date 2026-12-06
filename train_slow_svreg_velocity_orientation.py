"""Train Slow SVReg using only velocity and orientation tensor fields."""

from train_slow_svreg import EXPERIMENT_DEFAULTS, main


VELOCITY_ORIENTATION_DEFAULTS = (
    *EXPERIMENT_DEFAULTS,
    "dataset.num_chans=6",
    "dataset.included_fields=[t1_fields/velocity,t2_fields/D]",
    "train.run_name=slow-svreg-velocity-orientation",
    "train.results_suffix=slow-svreg-velocity-orientation",
)


if __name__ == "__main__":
    main(experiment_defaults=VELOCITY_ORIENTATION_DEFAULTS)
