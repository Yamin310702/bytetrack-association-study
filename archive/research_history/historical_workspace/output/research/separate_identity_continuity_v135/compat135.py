"""NumPy2 pickle-reader alias for the installed NumPy1.26 Torch environment.

Only the numeric._frombuffer module path changed; array values/data stay intact.
No training protocol/code/model change. Use: python compat135.py labels135.py.
"""
import sys,importlib,runpy
from pathlib import Path
import common135 as c
c.verify()
sys.modules.setdefault('numpy._core.numeric',importlib.import_module('numpy.core.numeric'))
c.save(c.OUT/'pickle_compatibility.json',dict(reason='V134 pickle made by NumPy2; Torch environment uses NumPy1.26.4',alias='numpy._core.numeric -> numpy.core.numeric',array_values_unchanged=True,protocol_unchanged=True,script_sha256=c.sha(__file__)))
runpy.run_path(str(Path(__file__).parent/sys.argv[1]),run_name='__main__')
