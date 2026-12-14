import numpy as np

from robotics_belief import Gaussian, project_point


def main() -> None:
    # Position in metres, yaw in radians. Covariances contain variances.
    pose = Gaussian([0, 0, 0], np.diag([0.04, 0.04, 0.01]), 0)
    t = 100_000_000
    prior = pose.predict([0.1, 0, 0.01], np.diag([0.01, 0.01, 0.001]), t, yaw_index=2)
    fix = Gaussian([0.09, 0.02, 0.015], np.diag([0.01, 0.01, 0.005]), t)
    ego = prior.update(fix, yaw_index=2)
    point = project_point(ego, [4, -1], np.diag([0.01, 0.04]))
    print(point.mean, point.cov, point.frame, point.stamp_ns)


if __name__ == "__main__":
    main()
