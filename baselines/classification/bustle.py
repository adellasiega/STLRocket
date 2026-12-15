"""BUSTLE, after Pigozzi, Medvet and Nenzi, "BUSTLE: a Versatile Tool for the Evolutionary Learning
of STL Specifications from Data" (Evolutionary Computation, 2024): a baseline of the comparison that
learns one STL formula per binary problem by grammar-guided genetic programming on its structure
(JGEA), each candidate's parameters set by a GP-based local search and then shifted between the
robustness distributions of the two classes ("bi-level"), maximizing the discrimination
G = (mean rho_p - mean rho_n) / (sd rho_p + sd rho_n). A series is positive iff rho >= 0.

The method is the authors' code (https://github.com/pigozzif/BUSTLESTLLearningFromData, MIT,
commit BUSTLE_COMMIT), used unchanged through bustle/BustleRunner.java, which runs the evolution
of its Main (evolver=bustle, mod=supervised, local=true) with the same classes and settings:
population 500, 50 generations, ramped half-and-half to depth 12, subtree mutation 0.2 and
crossover 0.8, tournament 5, enforced diversity. Install with scripts/setup_bustle.sh (clones the
pinned commit into external/bustle and unpacks the libgfortran its local search needs); BUSTLE_HOME
and BUSTLE_JAVA (a JDK >= 11, with the jdk.compiler module) override where it and java are.

Departures, needed for the multiclass, multivariate UEA datasets and their size:
  - multiclass by one-vs-rest, as ROGE (baselines.classification.roge): one BUSTLE per class,
    positive = the class, negative = all the others (a single one, for class 1, when there are
    two classes); a series goes to the class whose formula has the largest robustness (two
    classes: class 1 iff rho >= 0, as BUSTLE). The robustness is in comparable units across the
    per-class formulas since every model sees the same min-max scaled series;
  - BUSTLE trains on all the training series (its Main keeps 20% of them aside to report test
    accuracy);
  - the grammar is BUSTLE's grammar_local_search.bnf with <num_var> over the dataset's variables
    (x0, ..., x{C-1}) instead of x1; variables constant on train are left out (BUSTLE's min-max
    scaling divides by their range);
  - the series are min-max scaled per variable with the train bounds, as BUSTLE scales its data
    folder; test values may fall outside [0, 1]. BUSTLE scales the (already scaled) train data
    again, which is the identity;
  - compute budget: each binary run stops at the first generation boundary past time_limit_s
    (default 1 h of wall time on its threads), or after the 50 generations; the generations reached
    are recorded. A run whose initial population alone exceeds hard_limit_factor * time_limit_s
    is killed, and the classifier fails (no result for that run);
  - time is the sample index (times = 0, 1, ..., T - 1), as BUSTLE's own parser and the other STL
    baselines; its local search bounds the time parameters to [0, (T - 1) / 2], as BUSTLE.
BUSTLE has no capacity hyperparameter to tune, so there is no cross-validation. Its local search
samples with Math.random(), so runs with the same seed are not bit-identical.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

BUSTLE_COMMIT = "e945ad648036a05d788fe72f92b1ce6a41ddd98b"
PROJECT_DIR = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve().parent / "bustle" / "BustleRunner.java"
JARS = ("libs/JGEA.jar", "libs/moonlight.jar", "libs/jblas-1.2.4.jar", "target/STLRuleEvolutionaryInference.jar")

# BUSTLE's grammars, local search or not; their variable list is "<num_var> ::= x1"
GRAMMARS = {True: "grammars/grammar_local_search.bnf", False: "grammars/grammar.bnf"}


@dataclass
class BUSTLEOptions:
    generations: int = 50          # BUSTLE's Main
    time_limit_s: float = 3600.0   # per binary run, checked between generations
    hard_limit_factor: float = 3.0 # kill a run at hard_limit_factor * time_limit_s
    local: bool = True             # BUSTLE's local search (the bi-level method); False: the plain GP
    java_opts: list[str] = field(default_factory=list)   # e.g. ["-Xmx8g"]


def bustle_home() -> Path:
    return Path(os.environ.get("BUSTLE_HOME", PROJECT_DIR / "external" / "bustle"))


def java_command() -> str:
    return os.environ.get("BUSTLE_JAVA", "java")


def check_install() -> None:
    home = bustle_home()
    missing = [j for j in JARS if not (home / j).exists()]
    if missing:
        raise FileNotFoundError(f"BUSTLE not found in {home} (missing {missing}): run scripts/setup_bustle.sh "
                                "or set BUSTLE_HOME")
    if shutil.which(java_command()) is None:
        raise FileNotFoundError(f"java not found ({java_command()}): set BUSTLE_JAVA")


def grammar(variables, local: bool = True) -> str:
    """BUSTLE's grammar with <num_var> over the given variables."""
    text = (bustle_home() / GRAMMARS[local]).read_text()
    rule = re.compile(r"^<num_var> ::= .*$", re.M)
    if len(rule.findall(text)) != 1:
        raise ValueError(f"unexpected <num_var> rule in {GRAMMARS[local]}")
    return rule.sub(lambda _: "<num_var> ::= " + " | ".join(variables), text)


class MinMax:
    """Per-variable min-max scaling with the train bounds, as BUSTLE's SupervisedSignalBuilder;
    variables constant on train are dropped."""

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.lo_, self.hi_ = X.min(axis=(0, 2)), X.max(axis=(0, 2))
        self.keep_ = np.flatnonzero(self.hi_ > self.lo_)
        if len(self.keep_) == 0:
            raise ValueError("every variable is constant on train")
        self.variables_ = [f"x{c}" for c in self.keep_]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        k = self.keep_
        X = np.asarray(X, dtype=np.float64)[:, k]
        return (X - self.lo_[k, None]) / (self.hi_[k] - self.lo_[k])[:, None]


def write_series(path: Path, X: np.ndarray, variables) -> None:
    """BUSTLE's data.csv: a header of variable names, then one series per line, time-major."""
    flat = np.ascontiguousarray(np.transpose(X, (0, 2, 1))).reshape(len(X), -1)
    with open(path, "w") as f:
        f.write(",".join(variables) + "\n")
        np.savetxt(f, flat, fmt="%.9g", delimiter=",")


def read_result(path: Path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        key, _, value = line.partition("\t")
        out[key] = value
    return {"formula": out["formula"], "size": int(out["size"]), "generations": int(out["generations"]),
            "elapsed_s": int(out["elapsed_ms"]) / 1000, "G": -float(out["fitness"]),
            "train_rho": np.array([float(v) for v in out["train_rho"].split(",")]),
            "test_rho": np.array([float(v) for v in out["test_rho"].split(",")]) if out["test_rho"] else np.zeros(0)}


def _model_seed(seed: int, j: int) -> int:
    return int(np.random.SeedSequence([seed, j]).generate_state(1)[0] % (2 ** 31))


def _run_one(work: Path, j: int, positive: np.ndarray, seed: int, threads: int, opts: BUSTLEOptions) -> dict:
    """One binary BUSTLE in its own JVM: the formula, its robustness on the train and test series
    of work/ (in order), and diagnostics."""
    d = work / f"m{j}"
    (d / "data").mkdir(parents=True)
    for name in ("data.csv", "times.csv"):
        (d / "data" / name).symlink_to(work / name)
    (d / "data" / "labels.csv").write_text(",".join("1" if p else "-1" for p in positive) + "\n")
    home = bustle_home()
    cmd = [java_command(), *opts.java_opts, "-cp", os.pathsep.join(str(home / j_) for j_ in JARS), str(RUNNER),
           "train=data", f"test={work / 'test.csv'}", f"grammar={work / 'grammar.bnf'}", f"seed={seed}",
           f"threads={threads}", f"local={str(opts.local).lower()}", f"generations={opts.generations}",
           f"time_limit_s={opts.time_limit_s}", f"out={d / 'result.txt'}", f"log={d / 'generations.csv'}"]
    env = {**os.environ}
    dlibs = home / "dlibs"   # libgfortran.so.3 for jblas (scripts/setup_bustle.sh)
    if dlibs.is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(dlibs), env.get("LD_LIBRARY_PATH")]))
    t = time.perf_counter()
    with open(d / "stderr.txt", "w") as err:
        proc = subprocess.run(cmd, cwd=d, env=env, stdout=err, stderr=subprocess.STDOUT,
                              timeout=opts.hard_limit_factor * opts.time_limit_s + 600)
    if proc.returncode != 0 or not (d / "result.txt").exists():
        tail = (d / "stderr.txt").read_text()[-3000:]
        raise RuntimeError(f"BUSTLE model {j} failed (exit {proc.returncode}):\n{tail}")
    res = read_result(d / "result.txt")
    res["fit_s"] = time.perf_counter() - t
    res["seed"], res["threads"] = seed, threads
    res["history"] = (d / "generations.csv").read_text().splitlines()
    return res


class BUSTLEClassifier:
    """BUSTLE, multiclass by one-vs-rest (module docstring). fit also computes the robustness on
    X_test, since every model is a JVM run: predict(X) then reads it back (X must be X_test or the
    training series)."""

    def __init__(self, opts: BUSTLEOptions | None = None, seed: int = 0, n_jobs: int = 1,
                 n_parallel: int | None = None):
        self.opts, self.seed, self.n_jobs, self.n_parallel = opts or BUSTLEOptions(), seed, n_jobs, n_parallel

    def fit(self, X: np.ndarray, y: np.ndarray, X_test: np.ndarray):
        from concurrent.futures import ThreadPoolExecutor
        check_install()
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        self.model_classes_ = [1] if K == 2 else list(range(K))
        self.scaler_ = MinMax().fit(X)
        n_models = len(self.model_classes_)
        n_parallel = max(1, min(self.n_parallel or self.n_jobs, n_models, self.n_jobs))
        threads = max(1, self.n_jobs // n_parallel)
        with tempfile.TemporaryDirectory(prefix="bustle_") as tmp:
            work = Path(tmp)
            write_series(work / "data.csv", self.scaler_.transform(X), self.scaler_.variables_)
            write_series(work / "test.csv", self.scaler_.transform(X_test), self.scaler_.variables_)
            (work / "times.csv").write_text(",".join(str(t) for t in range(X.shape[2])) + "\n")
            (work / "grammar.bnf").write_text(grammar(self.scaler_.variables_, self.opts.local))
            jobs = [(work, j, y == self.classes_[k], _model_seed(self.seed, j), threads, self.opts)
                    for j, k in enumerate(self.model_classes_)]
            with ThreadPoolExecutor(n_parallel) as pool:   # each model is a subprocess
                self.models_ = list(pool.map(lambda a: _run_one(*a), jobs))
        self.n_parallel_, self.threads_ = n_parallel, threads
        self._X_train, self._X_test = X, X_test
        return self

    def robustness(self, X: np.ndarray) -> np.ndarray:
        """(N, n_models) robustness at time 0; column j is for class classes_[model_classes_[j]]."""
        if X is self._X_train:
            key = "train_rho"
        elif X is self._X_test:
            key = "test_rho"
        else:
            raise ValueError("BUSTLEClassifier predicts only the series given to fit (train or X_test)")
        return np.stack([m[key] for m in self.models_], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        rho = self.robustness(X)
        if len(self.classes_) == 2:
            return self.classes_[np.where(rho[:, 0] >= 0, 1, 0)]
        return self.classes_[np.argmax(rho, axis=1)]

    def formula_sizes(self) -> list[int]:
        return [m["size"] for m in self.models_]

    def to_json(self) -> dict:
        return {"options": asdict(self.opts), "seed": self.seed, "commit": BUSTLE_COMMIT,
                "n_parallel": self.n_parallel_, "threads": self.threads_,
                "variables": self.scaler_.variables_, "lo": self.scaler_.lo_.tolist(), "hi": self.scaler_.hi_.tolist(),
                "models": [{"class": self.classes_[k].item() if hasattr(self.classes_[k], "item") else self.classes_[k],
                            **{key: v for key, v in m.items() if key not in ("train_rho", "test_rho")}}
                           for k, m in zip(self.model_classes_, self.models_)]}
