# -*- coding: utf-8 -*-
from statistics import NormalDist


def threshold_floor(n_families, alpha=0.05):
    return NormalDist().inv_cdf(1.0 - alpha / max(1, int(n_families)))


if __name__ == "__main__":
    print("三家族 Bonferroni 門檻 %.3f;兩家族 %.3f" % (threshold_floor(3), threshold_floor(2)))
