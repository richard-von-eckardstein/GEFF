from collections.abc import Mapping

import numpy as np
from scipy.interpolate import CubicSpline
from tabulate import tabulate

from geff.bgtypes import BGSystem
from geff.mbm import GaugeSpec


class GEFError:
    def __init__(
        self,
        bg: BGSystem,
        spec: GaugeSpec,
        references: tuple = ("E", "B", "G"),
        cutoff: str = "kh",
        binning: int | None = 5,
        threshold: float = 0.025,
        verbose: bool = True,
        **integrator_kwargs,
    ):
        self.references = tuple(references)
        if not self.references or len(set(self.references)) != len(self.references):
            raise ValueError("References must be nonempty and unique.")

        self.verbose = verbose

        # Independent copy of the original time grid
        self.times = np.array(spec["t"], copy=True)

        # Compute raw errors once
        self.raw = self._estimate_error(bg, spec, cutoff, **integrator_kwargs)

        # Create binned errors according to initial binning choice
        self._processed = _ProcessedError(self.raw, self.times, binning, threshold)

    @property
    def processed(self):
        return self._processed

    def reprocess(self, binning, threshold):
        self._processed = _ProcessedError(self.raw, self.times, binning, threshold)
        return self

    def _estimate_error(
        self, bg: BGSystem, spec: GaugeSpec, cutoff: str = "kh", **integrator_kwargs
    ):
        self._log("Estimating GEF error based on mode-by-mode solution...")

        gf_mbm = spec.integrate(bg, n=0, cutoff=cutoff, **integrator_kwargs)
        gf_gef = self._get_reference_values(bg, spec, cutoff)

        errors = np.minimum(
            1e3, np.abs(gf_mbm[:, :, 0] - gf_gef) / np.maximum(np.abs(gf_gef), 1e-20)
        )

        return dict(zip(self.references, errors.T, strict=True))

    def _get_reference_values(self, bg: BGSystem, spec: GaugeSpec, cutoff: str = "kh"):
        units = bg.units
        try:
            bg.units = False

            scale = getattr(bg, cutoff)
            factor = (np.exp(bg.N) / scale) ** 4

            gf_gef = np.column_stack(
                [getattr(bg, ref) * factor for ref in self.references]
            )

            # Align the background with the spectrum's time grid
            bl, mask = spec._check_overlap(bg.t)

            if bl:
                return gf_gef[mask]

            return CubicSpline(bg.t, gf_gef, axis=0)(spec["t"])

        finally:
            bg.units = units

    def _log(self, message):
        if self.verbose:
            print(message)

    def summary(self):
        b = self.processed

        title = "Summary of estimated GEF vs. Mode-by-Mode errors"

        tspan_info = f"Time span: [{b.timespan[0]:.1f}, {b.timespan[-1]:.1f}]"
        bin_info = f"Number of bins: {b.n_bins}"
        samples_info = f"Samples per bin: {b.binning}"

        # Header
        lines = [title, "-" * len(title), "", tspan_info, bin_info, samples_info, ""]

        indices = self.references

        pattern = ["RMS", "final", "maximum"]

        row = [
            [
                f"{b.rms[index]:.1%}",
                f"{b.final[index]:.1%} (t={b.timespan[-1]:.1f})",
                f"{b.maximum[index]:.1%} (t={b.times[np.argmax(b[index])]:.1f})",
            ]
            for index in indices
        ]

        table = tabulate(row, headers=pattern, showindex=indices, tablefmt="simple")

        lines.append(table)

        if b.warning is not None:
            lines.append("")
            lines.append("Warning: " + b.warning)

        return "\n".join(lines)

    def print_summary(self):
        self._log(self.summary())


class _ProcessedError(Mapping):
    def __init__(self, raw, t, binning=5, threshold=0.025):
        is_pos_int = (
            isinstance(binning, (int, np.integer))
            and not isinstance(binning, (bool, np.bool_))
            and binning > 0
        )

        if binning is not None and not is_pos_int:
            raise ValueError("'binning' must be a positive integer or None.")

        if threshold is not None and not (np.isfinite(threshold) or threshold < 0):
            raise ValueError("'threshold' must be finite and nonnegative.")

        self.binning = binning
        self.threshold = threshold
        self._t = np.asarray(t)

        nt = len(self._t)
        if nt == 0:
            raise ValueError("The time grid must not be empty.")

        if not raw:
            raise ValueError("At least one error series is required.")

        if any(np.shape(err) != (nt,) for err in raw.values()):
            raise ValueError("Error series must match the time grid.")

        errors, starts, stops = self._bin_errors(raw, nt, binning)

        self.warning = None
        if threshold is None:
            self.threshold_reached = None
            self.failed_references = ()
            first = 0
        else:
            crossings = {
                name: np.flatnonzero(err < threshold) for name, err in errors.items()
            }

            self.failed_references = tuple(
                name for name, ind in crossings.items() if len(ind) == 0
            )

            self.threshold_reached = not self.failed_references

            first = (
                max(ind[0] for ind in crossings.values())
                if self.threshold_reached
                else 0
            )

            if not self.threshold_reached:
                self.warning = f"Initial-error threshold ({threshold:.1%}) not reached for {', '.join(self.failed_references)}. Estimated errors are likely unreliable."

        self._errors = {name: err[first:] for name, err in errors.items()}
        self.starts = starts[first:]
        self.stops = stops[first:]
        self.n_bins = len(starts)

    @staticmethod
    def _bin_errors(raw, nt, binning):
        """Average consecutive samples, with bins aligned from the right."""
        width = 1 if binning is None else binning

        stops = np.arange(nt, 0, -width)[::-1]
        starts = np.r_[0, stops[:-1]]

        errors = {
            name: np.array(
                [
                    err[start:stop].mean()
                    for start, stop in zip(starts, stops, strict=True)
                ]
            )
            for name, err in raw.items()
        }

        return errors, starts, stops

    # Mapping interface

    def __getitem__(self, name):
        return self._errors[name]

    def __iter__(self):
        return iter(self._errors)

    def __len__(self):
        return len(self._errors)

    # Coordinates

    @property
    def times(self):
        return (self._t[self.starts] + self._t[self.stops - 1]) / 2

    # Statistics
    @property
    def rms(self):
        return {name: np.sqrt(np.mean(err**2)) for name, err in self.items()}

    @property
    def maximum(self):
        return {name: np.max(err) for name, err in self.items()}

    @property
    def minimum(self):
        return {name: np.min(err) for name, err in self.items()}

    @property
    def initial(self):
        return {name: err[0] for name, err in self.items()}

    @property
    def final(self):
        return {name: err[-1] for name, err in self.items()}

    @property
    def timespan(self):
        return (self._t[self.starts[0]], self._t[self.stops[-1] - 1])
