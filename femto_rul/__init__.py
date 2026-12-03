"""Remaining useful life (RUL) prediction on the FEMTO (PRONOSTIA) bearing dataset.

The package bundles the three approaches of the thesis:

* ``im_CNN``    : time series -> image encoding -> EfficientNet-B0 regressor.
* ``ts_im_CNN`` : time series and its image encoding -> 1D CNN + EfficientNet-B0 regressor.
* ``pann``      : raw time series -> two Wavegram-Logmel-CNN14 networks (one per channel).

Run everything through ``main.py`` in the repository root.
"""
