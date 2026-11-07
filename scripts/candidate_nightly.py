"""Dedicated candidate paper task; no change to vinf.ops plan or main accounts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vinf.candidate_lane.lane import main
if __name__=='__main__':main()
