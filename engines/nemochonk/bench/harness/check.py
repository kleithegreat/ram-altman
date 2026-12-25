"""Offline check without a model: both agents answer through a fake endpoint, and every untouched task must fail its grade."""
import socket, subprocess, sys, tempfile, time
from pathlib import Path
import acp, run, tasks

PORT, bad = 18095, []
with tempfile.TemporaryDirectory(prefix="hc-") as name:
    d = Path(name)
    procs = [subprocess.Popen([sys.executable, str(acp.HERE/"fake.py"), str(PORT)], stdout=subprocess.DEVNULL),
             subprocess.Popen([sys.executable, str(acp.HERE/"relay.py"), "listen-unix", str(d/"s"), str(PORT)])]
    try:
        for _ in range(50):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", PORT)) == 0 and (d/"s").exists(): break
            time.sleep(.1)
        for h in sys.argv[1:] or ("vibe", "autolith"):
            work, state = d/h/"work", d/h/"state"
            work.mkdir(parents=True); state.mkdir()
            (d/h/"sock").mkdir(); (d/h/"sock/s").hardlink_to(d/"s")
            a, _, new = acp.start(h, work, state, d/h/"sock/s", PORT, 65536, d/h/"log")
            r = a.call("session/prompt", dict(sessionId=new["sessionId"], prompt=[dict(type="text", text="hi")]), 60)
            text = "".join(u["content"].get("text", "") for u in a.updates if u.get("sessionUpdate") == "agent_message_chunk")
            a.close()
            print(h, r.get("stopReason"), repr(text))
            if r.get("stopReason") != "end_turn" or "Done" not in text: bad.append(h)
    finally:
        for p in procs: p.terminate(); p.wait()
    for t in tasks.TASKS:
        run.prepare(t, d/t)
        g = run.grade(t, d/t)
        print(t, {k: v for k, v in g.items() if not k.endswith("_log")})
        if g["hidden"][0] == g["hidden"][1] or not g["hidden"][1]: bad.append(t)
sys.exit(f"failed: {bad}" if bad else 0)
