"""Correct a closing bracket in the frozen descriptive analysis script only."""
import common135 as c
import sys,importlib
c.verify();sys.modules.setdefault('numpy._core.numeric',importlib.import_module('numpy.core.numeric'))
s=(c.H/'analyse135.py').read_text();assert s.count("54,29)]);print")==1
s=s.replace("54,29)]);print","54,29)]]);print")
c.save(c.OUT/'analysis_correction.json',dict(reason='Missing list closing bracket in diagnostic key-case export; selection rule/model/training/predictions unchanged.',script_sha256=c.sha(__file__)))
exec(compile(s,str(c.H/'analyse135.py'),'exec'),{'__name__':'__main__','__file__':str(c.H/'analyse135.py')})
