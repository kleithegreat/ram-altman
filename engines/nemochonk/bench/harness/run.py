"""run.py vibe|autolith TASK SEED: one graded coding session on a fresh server (env QUANT, LIMIT).

See docs/long-agent.md#coding-tasks-in-two-harnesses."""
import json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import acp, tasks
ROOT = acp.ROOT; RUNS = ROOT/"build/harness"; sys.path.insert(0, str(ROOT))
from bench import harness as H
PORT, CTX, LIMIT = 18094, 65536, int(os.environ.get("LIMIT", 600))
BASE, QUANT = "dae3616", os.environ.get("QUANT", "GSQ-RCO-IQ2_S") # every run starts from the same tree
def sh(*c, **k): return subprocess.run(c, check=True, capture_output=True, text=True, **k).stdout
def prepare(task, work):
    work.mkdir(parents=True); subprocess.run(f"git -C {ROOT} archive {BASE} | tar -x -C {work} --exclude=results --exclude=AGENTS.md", shell=True, check=True)
    tasks.TASKS[task][0](work); g = ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    sh(*g, "init", "-q"); sh(*g, "add", "-A"); sh(*g, "commit", "-qm", "start")
def grade(task, work):
    with tempfile.TemporaryDirectory() as d:
        g = Path(d)/"g"; shutil.copytree(work, g, symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__")); own = (g/"tests").rename(g/"tests_agent")
        subprocess.run(f"git -C {ROOT} archive {BASE} tests | tar -x -C {g}", shell=True, check=True); (g/"hidden").mkdir(); (g/"hidden/test_hidden.py").write_text(tasks.TASKS[task][2])
        out = {}
        for name in ("hidden", "tests", "tests_agent"):
            r = subprocess.run(["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", "/nix", "/nix", "--ro-bind", "/etc", "/etc", "--ro-bind", "/run/current-system", "/run/current-system", "--ro-bind", "/bin", "/bin", "--ro-bind", "/usr", "/usr", "--bind", str(g), "/w", "--chdir", "/w", "python3", "-B", "-m", "unittest", "discover", "-s", name, "-t", name], env=dict(os.environ, PYTHONPATH="/w"), capture_output=True, text=True, timeout=120)
            n = re.search(r"Ran (\d+)", r.stderr); bad = sum(map(int, re.findall(r"(?:failures|errors)=(\d+)", r.stderr))); out[name] = [int(n[1]) - bad if n else 0, int(n[1]) if n else 0]
            if bad or not n: out[name + "_log"] = r.stderr[-1500:]
    return out
def server_stats(log):
    s = log.read_text(errors="replace"); p = [(float(a), int(b)) for a, b in re.findall(r"prompt eval time = +([\d.]+) ms / +(\d+) tokens", s)]; e = [(float(a), int(b)) for a, b in re.findall(r" eval time = +([\d.]+) ms / +(\d+) (?:runs|tokens)", re.sub(r"prompt eval time", "prompt_eval", s))]
    full = list(map(int, re.findall(r"task\.n_tokens = (\d+)", s))); ps, es = sum(x[1] for x in p), sum(x[1] for x in e)
    return dict(requests=len(p), prompt_tokens=sum(full), evaluated_tokens=ps, reused_pct=round(100*(1 - ps/max(1, sum(full))), 1), largest_prompt=max(full, default=0), import_s=round(sum(x[0] for x in p)/1e3, 1), reply_tokens=es, reply_s=round(sum(x[0] for x in e)/1e3, 1), reply_tps=round(es/max(.001, sum(x[0] for x in e)/1e3), 1))
if __name__ == "__main__":
    h, task, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); out = RUNS/f"{task}-{h}-{QUANT}-{seed}"; work = out/"work"; prepare(task, work); (out/"state").mkdir(); sock = Path(tempfile.mkdtemp(prefix="hs-"))/"s"
    log = RUNS/"log"
    def note(x):
        with log.open("a") as f: f.write(f"{time.strftime('%d %T')} {out.name} {x}\n"); f.flush(); os.fsync(f.fileno())
    if subprocess.run("journalctl -k -b --no-pager | grep -Eiq 'Xid \\(|machine check|hardware error|mce: \\[|out of memory'", shell=True).returncode == 0: sys.exit("kernel error")
    note("start"); time.sleep(20); srv = open(out/"server.log", "w"); proc = subprocess.Popen([str((ROOT/"build/server-nemochonk/bin/ram-nemochonk").resolve()), "--quant", QUANT, "--budget", str(CTX), "--host-pool", "auto", "--port", str(PORT), "--seed", str(seed), "--verbosity", "4"], stdout=srv, stderr=subprocess.STDOUT)
    relay = subprocess.Popen([sys.executable, str(acp.HERE/"relay.py"), "listen-unix", str(sock), str(PORT)]); rec = dict(harness=h, task=task, seed=seed, limit_s=LIMIT, context=CTX, quant=QUANT, base=BASE)
    try:
        H.wait_health(f"http://127.0.0.1:{PORT}", proc=proc); a, init, new = acp.start(h, work, out/"state", sock, PORT, CTX, out/"acp.log"); rec["version"] = init.get("agentInfo", {}).get("version"); t = time.time()
        try: r = a.call("session/prompt", dict(sessionId=new["sessionId"], prompt=[dict(type="text", text=tasks.TASKS[task][1])]), LIMIT); rec.update(stop=r.get("stopReason"), timed_out=r["timed_out"])
        except Exception as e: rec["failure"] = repr(e)[:400]
        rec["wall_s"] = round(time.time() - t, 1); rec["tool_calls"] = sum(u.get("sessionUpdate") == "tool_call" for u in a.updates); a.close()
    finally: proc.terminate(); proc.wait(); srv.close(); relay.terminate()
    rec.update(server_stats(out/"server.log")); rec["diff"] = sh("git", "-C", str(work), "diff", "--stat", "HEAD").strip().splitlines()[-1:]; rec["grade"] = grade(task, work); rec["passed"] = all(rec["grade"][k][0] == rec["grade"][k][1] > 0 for k in ("hidden", "tests", "tests_agent"))
    (out/"record.json").write_text(json.dumps(rec)); note(f"end passed={rec['passed']}"); print(json.dumps({k: v for k, v in rec.items() if not k.endswith('_log')}))
