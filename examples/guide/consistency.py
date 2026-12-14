from robotics_belief import Gaussian, nees, nis, observability_rank


def main() -> None:
    # World x in metres, velocity in m/s. A position measurement arrives at 1 s.
    prior = Gaussian([2, 1], [[0.4, 0.1], [0.1, 0.2]], 1_000_000_000)
    fix = Gaussian([2.2], [[0.09]], prior.stamp_ns)
    h = [[1, 0]]
    print(nis(prior, fix, h))
    print(observability_rank([[1, 1], [0, 1]], h))
    posterior = prior.condition(fix, h)
    print(nees(posterior, [2.1, 0.9], stamp_ns=prior.stamp_ns, frame="world"))


if __name__ == "__main__":
    main()
