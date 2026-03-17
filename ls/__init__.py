from pathlib import Path

# Point this lightweight namespace package at the repo root so `ls.Solver` works.
__path__ = [str(Path(__file__).resolve().parent.parent)]


