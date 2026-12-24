"""Parallel per-sequence execution of the frozen cache function; mathematical code unchanged."""
from pathlib import Path
import ast,hashlib,json,sys
H=Path(__file__).resolve().parent

def main(scene):
 source=(H/'pipeline.py').read_text();plan=json.loads((H/'results/evaluation_plan.json').read_text());assert hashlib.sha256(source.encode()).hexdigest()==plan['code'][str(H/'pipeline.py')];assert scene in plan['selected']
 # Extract exactly the original function source, adding only a sequence-list filter.
 tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cache');function=ast.get_source_segment(source,node);anchor="for s in seqs:";assert function.count(anchor)==1;function=function.replace(anchor,"for s in [q for q in seqs if q['sequence']==CACHE_SEQUENCE]:")
 import pipeline
 namespace=dict(vars(pipeline));namespace['CACHE_SEQUENCE']=scene;exec(compile(function,str(H/'pipeline.py'), 'exec'),namespace);namespace['cache']()
if __name__=='__main__':main(sys.argv[1])
