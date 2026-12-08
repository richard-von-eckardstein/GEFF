from pathlib import Path

import numpy as np

from geff import GaugeSpec, compile_model

BASEPATH = Path(__file__).parent
DATAPATH = BASEPATH / ".." / "data"


class DevDataSet:
    def __init__(self, beta, modelname):
        self.beta = beta
        self.modelname = modelname
        self.model = self._define_model()

        # define path variables
        self.paths = {
            "gef": DATAPATH / ("gef" + f"_{modelname}_b{beta}.dat"),
            "mbm": DATAPATH / ("mbm" + f"_{modelname}_b{beta}.npz"),
        }

    def get_data(self):
        if not all(self._check_data().values()):
            print("Some data is missing for this test. Recalculating...")
            self._compute_data()

        return self._load_data()

    def clear_data(self):
        for path in self.paths.values():
            path.unlink()

    def _define_model(self):
        gef = compile_model(self.modelname)

        m = 6e-6
        phi = 15.55
        dphi = -np.sqrt(2 / 3) * m
        def V(x):
            return 1 / 2 * m**2 * x**2
        def dV(x):
            return m**2 * x

        indic = {"phi": phi, "dphi": dphi, "V": V, "dV": dV, "beta": self.beta}

        if self.modelname != "pai":
            indic.update({"rhoChi": 0})

        return gef(**indic)

    def _compute_data(self):
        sys, spec, info = self.model.run()

        if info.success:
            sys.save_variables(self.paths["gef"])
            spec.save_spec(self.paths["mbm"])
        else:
            raise RuntimeError("GEF run not successful")

    def _check_data(self):
        checks = {}

        for key, path in self.paths.items():
            checks[key] = path.exists()

        return checks

    def _load_data(self):
        checks = self._check_data()

        errs = []

        if checks["gef"]:
            sys = self.model.load_GEFdata(self.paths["gef"])
        else:
            errs.append("no GEF file")

        if checks["mbm"]:
            spec = GaugeSpec.read_spec(self.paths["mbm"])
        else:
            errs.append("no MbM file")

        if errs:
            errmsg = " and ".join(errs)
            errmsg = errmsg[0].upper() + errmsg[1:] + "found."
            raise FileNotFoundError(errmsg)

        return sys, spec
