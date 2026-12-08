"""Commonly used variables, constants and functions used to describe the evolution of the homogeneous cosmological background during axion inflation."""

from geff.bgtypes import define_const, define_func, define_gauge, define_var

t = define_var("t", -1, 0, "cosmic time")
N = define_var("N", 0, 0, "e-folds")
a = define_var("a", 0, 0, "scale factor")
H = define_var("H", 1, 0, "Hubble rate")

# Inflaton  variables:
phi = define_var("phi", 0, 1, "inflaton expectation value")
dphi = define_var("dphi", 1, 1, "inflaton velocity")
ddphi = define_var("ddphi", 2, 1, "inflaton acceleration")

# Inflaton potential
V = define_func("V", [phi], 2, 2, "scalar potential")
dV = define_func("dV", [phi], 2, 1, "scalar-potential derivative")

# Gauge-field variables:
E = define_var("E", 4, 0, "electric-field expectation value, E^2")
B = define_var("B", 4, 0, "magnetic-field expectation value, B^2")
G = define_var("G", 4, 0, "Chern-Pontryagin expectation value, -E.B")

# Auxiliary quantities:
xi = define_var("xi", 0, 0, "instability parameter")
kh = define_var("kh", 1, 0, "instability scale")

# constants
beta = define_const("beta", 0, -1, "inflaton--gauge-field coupling beta/Mp")

# basic gauge-field
GF = define_gauge("GF", [E, B, G], kh)
