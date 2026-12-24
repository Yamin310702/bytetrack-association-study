"""Reuse unchanged matched-budget training/replay/native metric implementations."""
import common132 as c
import sys
def main(step):
 c.verify()
 if step=='train':
  import train131 as m;m.c=c;m.main()
 elif step=='replay':
  import replay131 as m;m.c=c;m.main()
 elif step=='evaluate':
  import evaluate131 as m;m.OUT=c.OUT;m.main()
 else:raise ValueError(step)
if __name__=='__main__':main(sys.argv[1])
