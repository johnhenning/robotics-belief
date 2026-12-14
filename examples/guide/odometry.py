from math import cos, sin

import numpy as np

from robotics_belief import Gaussian, ekf_predict, ekf_update


def main() -> None:
    def odometry(x: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
        dx, dy = 0.1 * cos(x[2]), 0.1 * sin(x[2])
        return x + [dx, dy, 0.03], [[1, 0, -dy], [0, 1, dx], [0, 0, 1]]

    state = Gaussian([0, 0, 0], np.eye(3) * 0.01, 0)
    prior = ekf_predict(state, odometry, np.eye(3) * 0.0001, 100_000_000, yaw_index=2)
    heading = Gaussian([0.04], [[0.0004]], prior.stamp_ns)
    posterior = ekf_update(
        prior, heading, lambda x: ([x[2]], [[0, 0, 1]]), yaw_index=2, bearing_index=0
    )
    print(posterior.mean, posterior.cov)


if __name__ == "__main__":
    main()
