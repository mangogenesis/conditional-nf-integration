#!/usr/bin/env python3
"""Massless tree-level q qbar -> e- e+ with photon and finite-width Z exchange.

Implements the partonic angular density, an exact angular integral, and
an analytic upper envelope on an angular and invariant-mass rectangle.
Masses and energies are in GeV. Cross sections are in GeV^-2.
"""

import argparse
from dataclasses import dataclass
import json
import math

QUARK_CHARGES = {
    'u': (2 / 3, .5), 'c': (2 / 3, .5), 't': (2 / 3, .5),
    'd': (-1 / 3, -.5), 's': (-1 / 3, -.5), 'b': (-1 / 3, -.5),
}


@dataclass(frozen=True)
class NeutralCurrent:
    alpha: float = 1 / 128
    sin2_theta_w: float = .23122
    z_mass: float = 91.1876
    z_width: float = 2.4952
    include_z: bool = True

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.alpha, self.sin2_theta_w, self.z_mass, self.z_width)):
            raise ValueError('Require positive finite electroweak inputs')
        if self.sin2_theta_w >= 1:
            raise ValueError('Require sin²(theta_W) < 1')

    def _coefficients(self, flavor):
        charge, isospin = QUARK_CHARGES[flavor]
        sw2 = self.sin2_theta_w
        e2 = 4 * math.pi * self.alpha
        weak = e2 / (sw2 * (1 - sw2))
        quark = isospin - charge * sw2, -charge * sw2
        electron = -.5 + sw2, sw2
        return -e2 * charge, tuple(weak * quark[i] * electron[j] if self.include_z else 0.
                                   for i, j in ((0, 0), (1, 1), (0, 1), (1, 0)))

    def _angular_coefficients(self, flavor, s):
        photon, z_couplings = self._coefficients(flavor)
        z_prop = 1 / complex(s - self.z_mass**2, self.z_mass * self.z_width)
        power = [abs(photon / s + coupling * z_prop)**2 for coupling in z_couplings]
        pref = s / (128 * math.pi * 3)
        return pref * (power[0] + power[1]), pref * (power[2] + power[3])

    @staticmethod
    def _check_region(s_lo, s_hi, z_lo, z_hi):
        if (not all(map(math.isfinite, (s_lo, s_hi, z_lo, z_hi)))
                or not 0 < s_lo <= s_hi or not -1 <= z_lo <= z_hi <= 1):
            raise ValueError('Require finite 0 < s_lo <= s_hi and -1 <= z_lo <= z_hi <= 1')

    def density(self, flavor, s, z):
        """d sigma / d cos(theta), with theta measured from the quark."""
        self._check_region(s, s, z, z)
        plus, minus = self._angular_coefficients(flavor, s)
        return plus * (1 + z)**2 + minus * (1 - z)**2

    def angular_integral(self, flavor, s, z_lo=-1., z_hi=1.):
        """Exact antiderivative of the angular density at fixed s."""
        self._check_region(s, s, z_lo, z_hi)
        plus, minus = self._angular_coefficients(flavor, s)
        return (plus * ((1 + z_hi)**3 - (1 + z_lo)**3)
                + minus * ((1 - z_lo)**3 - (1 - z_hi)**3)) / 3

    def upper_bound(self, flavor, s_lo, s_hi, z_lo=-1., z_hi=1.):
        """Real-arithmetic bound on d sigma / dz over a closed rectangle."""
        self._check_region(s_lo, s_hi, z_lo, z_hi)
        if s_lo == s_hi:
            return max(self.density(flavor, s_lo, z) for z in (z_lo, z_hi))
        photon, z_couplings = self._coefficients(flavor)
        pole = self.z_mass**2
        distance = max(s_lo - pole, pole - s_hi, 0.)
        z_min = math.hypot(distance, self.z_mass * self.z_width)
        power = [(abs(photon) / s_lo + abs(coupling) / z_min)**2
                 for coupling in z_couplings]
        plus, minus = power[0] + power[1], power[2] + power[3]
        return s_hi / (128 * math.pi * 3) * max(
            plus * (1 + z)**2 + minus * (1 - z)**2 for z in (z_lo, z_hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flavor', choices=QUARK_CHARGES, default='u')
    parser.add_argument('--mass', type=float, default=91.1876, help='Partonic invariant mass in GeV')
    parser.add_argument('--mass-lo', type=float, default=80.)
    parser.add_argument('--mass-hi', type=float, default=100.)
    parser.add_argument('--z-lo', type=float, default=-1.)
    parser.add_argument('--z-hi', type=float, default=1.)
    parser.add_argument('--photon-only', action='store_true')
    args = parser.parse_args()
    if not (0 < args.mass_lo <= args.mass <= args.mass_hi):
        parser.error('Require 0 < mass_lo <= mass <= mass_hi')
    model = NeutralCurrent(include_z=not args.photon_only)
    s = args.mass**2
    print(json.dumps({
        'flavor': args.flavor,
        'invariant_mass_gev': args.mass,
        'angular_integral_gev_minus_2': model.angular_integral(args.flavor, s, args.z_lo, args.z_hi),
        'sharp_angular_density_bound_gev_minus_2':
            model.upper_bound(args.flavor, s, s, args.z_lo, args.z_hi),
        'mass_window_density_bound_gev_minus_2':
            model.upper_bound(args.flavor, args.mass_lo**2, args.mass_hi**2, args.z_lo, args.z_hi),
    }, indent=2))


if __name__ == '__main__':
    main()
