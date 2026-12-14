import numpy as np

from robotics_belief import Gaussian, predict_velocity


def main() -> None:
    t = 100_000_000
    track = Gaussian([4, 1, 1, 0], np.diag([0.04, 0.04, 1, 1]), 0)
    forecast = predict_velocity(track, t, acceleration_sigma_mps2=1.5)
    measured = Gaussian([4.2, 0.9], np.diag([0.01, 0.01]), t)
    corrected = forecast.condition(measured, np.eye(2, 4))
    print(corrected.mean, corrected.cov)


if __name__ == "__main__":
    main()
