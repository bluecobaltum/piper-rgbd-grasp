"""Small, bounded set of upward lift directions for simulation preview."""


def upward_offsets():
    """Each straight segment rises 10 cm, optionally moving 5 cm sideways."""
    return ((0., 0., .10), (.05, 0., .10), (-.05, 0., .10),
            (0., .05, .10), (0., -.05, .10))
