/**
 * Exact one-dimensional quantum models for the wavefunction learning site.
 *
 * All plotted amplitudes below are dimensionless normalized amplitudes:
 *   well:       u = x/L,   phi = sqrt(L) psi;
 *   finite well:u = x/a,   phi = sqrt(a) psi, full well width = 2a;
 *   oscillator:q = x/ell, phi = sqrt(ell) psi, ell = sqrt(hbar/(m omega)).
 *
 * The finite well is normalized on the entire real line, never on its plot
 * window. Barrier transmission is a probability-current ratio and does not
 * require normalizing an infinitely extended incident plane wave.
 */

const PI = Math.PI;
const H = 6.62607015e-34; // J s, exact SI defining constant.
const ELECTRON_MASS = 9.1093837139e-31; // kg.
const ELEMENTARY_CHARGE = 1.602176634e-19; // J per eV, exact.
const ELECTRON_WELL_EV_NM2 = H * H /
  (8 * ELECTRON_MASS * ELEMENTARY_CHARGE * 1e-18);

function finite(value, name) {
  if (!Number.isFinite(value)) throw new RangeError(`${name} must be finite`);
  return value;
}

function positiveInteger(value, name) {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`${name} must be a positive integer`);
  }
}

function unitWeight(weight) {
  finite(weight, 'weight');
  if (weight < 0 || weight > 1) throw new RangeError('weight must be in [0, 1]');
}

function clampProbability(value) {
  return Math.min(1, Math.max(0, value));
}

// Reversed draggable endpoints still mean the interval between those points.
// Any part of that interval outside the infinitely deep well has zero density.
function wellInterval(a, b) {
  finite(a, 'a');
  finite(b, 'b');
  return [Math.max(0, Math.min(1, Math.min(a, b))),
    Math.max(0, Math.min(1, Math.max(a, b)))];
}

/** sqrt(L) psi_n, using u=x/L. The hard-wall endpoints are exactly zero. */
export function wellPsi(n, u) {
  positiveInteger(n, 'n');
  finite(u, 'u');
  if (u <= 0 || u >= 1) return 0;
  return Math.SQRT2 * Math.sin(n * PI * u);
}

/** L |psi_n|^2, not physical density per nm. */
export function wellDensity(n, u) {
  const psi = wellPsi(n, u);
  return psi * psi;
}

/** Exact probability in a dimensionless well interval; endpoints are sorted. */
export function wellProbability(n, a, b) {
  positiveInteger(n, 'n');
  const [lo, hi] = wellInterval(a, b);
  const k = 2 * n * PI;
  return clampProbability(hi - lo - (Math.sin(k * hi) - Math.sin(k * lo)) / k);
}

/** Energy in eV of an electron in an infinite well of width Lnm nanometres. */
export function electronEnergy(n, Lnm) {
  positiveInteger(n, 'n');
  finite(Lnm, 'Lnm');
  if (Lnm <= 0) throw new RangeError('Lnm must be positive');
  return ELECTRON_WELL_EV_NM2 * n * n / (Lnm * Lnm);
}

/**
 * L |Psi|^2 for sqrt(weight) phi_1 + sqrt(1-weight) exp(i phase) phi_2.
 * phase is the relative phase in radians. An overall phase cannot change this.
 */
export function coherentDensity(u, phase, weight = 0.5) {
  finite(phase, 'phase');
  unitWeight(weight);
  const a = Math.sqrt(weight) * wellPsi(1, u);
  const b = Math.sqrt(1 - weight) * wellPsi(2, u);
  const re = a + b * Math.cos(phase);
  const im = b * Math.sin(phase);
  return re * re + im * im;
}

/** Exact interval probability for the same coherent state as coherentDensity. */
export function coherentProbability(a, b, phase, weight = 0.5) {
  finite(phase, 'phase');
  unitWeight(weight);
  const [lo, hi] = wellInterval(a, b);
  const crossIntegral = (Math.sin(PI * hi) - Math.sin(PI * lo)) / PI -
    (Math.sin(3 * PI * hi) - Math.sin(3 * PI * lo)) / (3 * PI);
  return clampProbability(
    weight * wellProbability(1, lo, hi) +
    (1 - weight) * wellProbability(2, lo, hi) +
    2 * Math.sqrt(weight * (1 - weight)) * Math.cos(phase) * crossIntegral
  );
}

/**
 * Even ground state of a finite well: V=0 for |x|<a, V=V0 outside.
 * z0 = a sqrt(2 m V0)/hbar. The interface u=+-1 fixes the full width to 2a.
 *
 * Returned z is ka; kappa is the DIMENSIONLESS decay constant kappa*a.
 * normalization is the amplitude multiplier C, not its square or denominator.
 * energyRatio is E/V0 (not absolute energy).
 * extent is a plotting half-width in x/a, leaving < exp(-8) total probability
 * offscreen. That tiny omitted tail does not alter the normalization.
 * Intended interactive z0 range: 0.4..5; any finite positive z0 is accepted.
 */
export function finiteWell(z0) {
  finite(z0, 'z0');
  if (z0 <= 0) throw new RangeError('z0 must be positive');
  let lo = 0;
  let hi = Math.min(z0, PI / 2 - 1e-12);
  for (let i = 0; i < 80; i++) {
    const z = (lo + hi) / 2;
    const f = z * Math.tan(z) - Math.sqrt(Math.max(0, z0 * z0 - z * z));
    if (f > 0) hi = z;
    else lo = z;
  }
  const z = (lo + hi) / 2;
  // Using the matched derivative expression avoids subtractive cancellation
  // in sqrt(z0^2-z^2) for very shallow wells.
  const kappa = z * Math.tan(z);
  const cosZ = Math.cos(z);
  const denominator = 1 + Math.sin(2 * z) / (2 * z) + cosZ * cosZ / kappa;
  const normalization = 1 / Math.sqrt(denominator);
  const outsideProbability = cosZ * cosZ / (kappa * denominator);
  const energyRatio = (z / z0) ** 2;
  const extent = Math.max(3, 1 + 4 / kappa);

  function psi(u) {
    finite(u, 'u');
    const radius = Math.abs(u);
    if (radius <= 1) return normalization * Math.cos(z * u);
    return normalization * cosZ * Math.exp(-kappa * (radius - 1));
  }

  function density(u) {
    const amplitude = psi(u);
    return amplitude * amplitude;
  }

  return {z, kappa, normalization, outsideProbability, energyRatio, psi, density, extent};
}

/**
 * Exact current transmission through a rectangular barrier, 0 < E/V0 < 1.
 * r = E/V0.
 * d = a sqrt(2 m V0)/hbar is a geometric dimensionless width, NOT kappa*a.
 * Internally kappa*a = d sqrt(1-r). Keeping d fixed thus keeps the physical
 * barrier fixed while changing the incident energy ratio r.
 */
export function barrierTransmission(r, d) {
  finite(r, 'r');
  finite(d, 'd');
  if (r <= 0 || r >= 1) throw new RangeError('r must be strictly between 0 and 1');
  if (d < 0) throw new RangeError('d must be nonnegative');
  const s = d * Math.sqrt(1 - r);
  return 1 / (1 + Math.sinh(s) ** 2 / (4 * r * (1 - r)));
}

/** sqrt(ell) psi_n with q=x/ell; n=0 is the ground state, n may be 0..4. */
export function oscillatorPsi(n, q) {
  if (!Number.isInteger(n) || n < 0 || n > 4) {
    throw new RangeError('oscillator n must be an integer in [0, 4]');
  }
  finite(q, 'q');
  let hermite = 1;
  if (n >= 1) {
    let previous = 1;
    hermite = 2 * q;
    for (let j = 2; j <= n; j++) {
      const next = 2 * q * hermite - 2 * (j - 1) * previous;
      previous = hermite;
      hermite = next;
    }
  }
  const factorials = [1, 1, 2, 6, 24];
  return PI ** (-0.25) * hermite * Math.exp(-q * q / 2) /
    Math.sqrt(2 ** n * factorials[n]);
}

/** ell |psi_n|^2 in dimensionless position q=x/ell. */
export function oscillatorDensity(n, q) {
  const psi = oscillatorPsi(n, q);
  return psi * psi;
}

/** Composite Simpson integration over a finite interval; useful for checks. */
export function integrate(fn, a, b, steps = 1024) {
  if (typeof fn !== 'function') throw new TypeError('fn must be a function');
  finite(a, 'a');
  finite(b, 'b');
  finite(steps, 'steps');
  if (steps < 2 || steps > 2e6) throw new RangeError('steps must be in [2, 2000000]');
  if (a === b) return 0;
  let count = Math.ceil(steps);
  if (count % 2) count += 1;
  const h = (b - a) / count;
  let sum = finite(fn(a), 'integrand') + finite(fn(b), 'integrand');
  for (let i = 1; i < count; i++) {
    sum += (i % 2 ? 4 : 2) * finite(fn(a + i * h), 'integrand');
  }
  return sum * h / 3;
}
