"""M15 streaming: bench/stream/run_stream.py unchanged, with the server on mouseb (wired, 1 Gbit/s)
instead of the laptop (no wired link now). The laptop still drives the run and talks to the boards.
  python3 stream_m15.py BOARD PLAN     (BOARD = pi4 | pi2; PLAN = correct | sweep | long)
Summaries: bench/rerun_fanless_2026-12/stream/summary_<board>_<plan>.json."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream"))
import run_stream as R  # noqa: E402

R.LAPTOP = "192.168.1.117"                       # mouseb's wired address; the boards connect here
R.SERVER = str(HERE / "srv_mouseb.sh")
R.BOARDS["pi2"]["ssh"] = "mousej"                 # the M9 alias (vegsjumper) is stale; Tailscale name
R.HERE = HERE / "stream"                          # summaries and kept raw files go here, not over M9's
R.HERE.mkdir(exist_ok=True)
R.SCRATCH = Path("/tmp/claude-1000/m15_stream_scratch")
R.main()
