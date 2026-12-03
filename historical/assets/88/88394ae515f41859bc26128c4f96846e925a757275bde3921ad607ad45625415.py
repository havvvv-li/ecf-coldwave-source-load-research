"""Exercise real production checks; replace fitting at the final boundary only."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import d1_run as entry
from h96_data import require,read
from runtime import write_json

def main():
    before=entry.ROOT.parent/entry.FORMAL
    require(not before.exists(),"formal output must be absent for this acceptance")
    _,_,_,_,_,_,plan,preflight=entry.common_preflight()
    pending=read(entry.ROOT/entry.PENDING)
    class BoundaryReached(Exception):
        pass
    called=[]
    def boundary(*args,**kwargs):
        require(args[5]==plan,"preflight/run exact plan")
        called.append(True)
        raise BoundaryReached()
    with tempfile.TemporaryDirectory(prefix="D1_ENTRY_TEST_",dir=entry.ROOT.parent) as name:
        test=Path(name)/"TEST_ONLY_NOT_RESEARCHER_APPROVAL.json"
        write_json(test,dict(pending,status=entry.APPROVED,researcher="SYNTHETIC_ENTRY_TEST_ONLY_NO_FITTING",
                            approved_plan_sha256=pending["plan_sha256"]))
        with patch.object(sys,"argv",["d1_run.py","run","--approval",str(test)]),patch.object(entry,"execute",boundary):
            try:
                entry.main()
            except BoundaryReached:
                pass
            else:
                raise AssertionError("execution boundary not reached")
    require(called==[True] and not before.exists(),"zero real output or fitting")
    write_json(entry.ROOT/"REAL_ENTRY_ACCEPTANCE.json",dict(status="PASS",root=str(entry.ROOT),python=sys.executable,
               preflight_and_run_same_checks=True,plan_sha256=pending["plan_sha256"],
               real_data_and_anchors="PASS",allocation="PASS",test_authorization="temporary fixture, deleted",
               execution="intercepted immediately before execute; no real optimizer update",
               formal_output="ABSENT",formal_training="NOT STARTED",final_test="SEALED"))

if __name__=="__main__":
    main()
