"""Model file for the pipeline stage (pp) gloo test of `truestar parallel`: the tiny transformer of
tests/parallel_models.py as an nn.Sequential, whose children the stages split."""

import parallel_models as M


def get_model():
    return M.stack()


def get_inputs():
    return M.tiny_inputs()
