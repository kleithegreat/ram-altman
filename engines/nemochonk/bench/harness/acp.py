"""Drive one agent over ACP inside a sandbox without internet. See docs/long-agent.md#coding-tasks-in-two-harnesses."""
import getpass, json, os, queue, shutil, subprocess, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
BINARY = dict(vibe=(ROOT/"build/vibe/bin/vibe-acp").resolve(), autolith=Path(shutil.which("autolith") or "autolith").resolve())
TASK_PATH = f"/run/current-system/sw/bin:/etc/profiles/per-user/{getpass.getuser()}/bin" # what the agent may run

VIBE_TOML = '''active_model = "nemochonk"
enable_telemetry = false
enable_update_checks = false
enable_auto_update = false
default_approval_policy = "auto-approve"

[[providers]]
name = "ram"
api_base = "http://127.0.0.1:{port}/v1"
api_style = "openai"
backend = "generic"

[[models]]
name = "nemochonk"
provider = "ram"
alias = "nemochonk"
temperature = 1.0
thinking = "high"
max_context_length = {ctx}
'''
INIT_LISP = '''(in-package #:autolith)
(register-provider "ram"
 :description "local server"
 :family ':ram
 :protocol ':chat-completions
 :endpoint "http://127.0.0.1:{port}/v1/chat/completions"
 :models '((:name "nemochonk" :context-window {ctx} :reasoning-efforts ("high")))
 :factory (lambda (configuration &key reasoning-summaries-p)
            (declare (ignore reasoning-summaries-p))
            (openai-compatible-provider-create configuration
              :name "ram" :family ':ram :reasoning-parameter "reasoning_effort"
              :api-key-environment-variable "RAM_API_KEY")))
'''

def command(harness, work, state, sock, port, ctx):
    home = state/"home"; (home/".vibe").mkdir(parents=True, exist_ok=True); (home/".config/autolith").mkdir(parents=True, exist_ok=True)
    (home/".vibe/config.toml").write_text(VIBE_TOML.format(port=port, ctx=ctx)); (home/".config/autolith/init.lisp").write_text(INIT_LISP.format(port=port, ctx=ctx))
    box = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", "/nix", "/nix", "--ro-bind", "/etc", "/etc", "--ro-bind", "/run/current-system", "/run/current-system", "--ro-bind", "/bin", "/bin", "--ro-bind", "/usr", "/usr",
           "--bind", str(home), "/home/agent", "--bind", str(work), "/work", "--ro-bind", str(HERE/"relay.py"), "/relay.py", "--bind", str(sock.parent), "/sock", "--chdir", "/work"]
    for k, v in dict(HOME="/home/agent", PATH=TASK_PATH, USER="agent", TERM="dumb", LANG="C.UTF-8", DO_NOT_TRACK="1", AUTOLITH_TELEMETRY="off", VIBE_HOME="/home/agent/.vibe", RAM_API_KEY="local", XDG_RUNTIME_DIR="/tmp", AUTOLITH_MODEL="nemochonk", AUTOLITH_MODEL_PROVIDER="ram").items():
        box += ["--setenv", k, v]
    agent = str(BINARY["vibe"]) if harness == "vibe" else f"{BINARY['autolith']} acp --provider ram --model nemochonk --permissions full"
    return box + ["bash", "-c", f"python3 /relay.py listen-tcp {port} /sock/{sock.name} & sleep 0.5; exec {agent}"]

class Acp:
    def __init__(self, cmd, log):
        self.log = open(log, "w"); self.err = open(str(log) + ".err", "w"); self.n = 0; self.q = queue.Queue(); self.updates = []
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        threading.Thread(target=self.read, daemon=True).start()
    def read(self):
        for line in self.p.stdout:
            self.log.write(f"{time.time():.3f} < {line}"); self.log.flush()
            try: self.q.put(json.loads(line))
            except ValueError: pass
        self.q.put(None)
    def send(self, m):
        self.log.write(f"{time.time():.3f} > {json.dumps(m)}\n"); self.p.stdin.write(json.dumps(m) + "\n"); self.p.stdin.flush()
    def call(self, method, params, limit):
        self.n += 1; me = self.n; self.send(dict(jsonrpc="2.0", id=me, method=method, params=params)); end = time.time() + limit; cancelled = False
        while True:
            try: m = self.q.get(timeout=max(.1, end - time.time()))
            except queue.Empty:
                if method == "session/prompt" and not cancelled:
                    cancelled = True; end = time.time() + 30; self.send(dict(jsonrpc="2.0", method="session/cancel", params=dict(sessionId=params["sessionId"]))); continue
                raise TimeoutError(method)
            if m is None: raise RuntimeError(f"agent ended during {method}")
            if m.get("id") == me and "method" not in m:
                if "error" in m: raise RuntimeError(f"{method}: {m['error']}")
                return dict(m["result"] or {}, timed_out=cancelled)
            if m.get("method") == "session/request_permission":
                o = m["params"]["options"]; pick = next((x for k in ("allow_always", "allow_once") for x in o if x.get("kind") == k), o[0])
                self.send(dict(jsonrpc="2.0", id=m["id"], result=dict(outcome=dict(outcome="selected", optionId=pick["optionId"]))))
            elif "method" in m and "id" in m: self.send(dict(jsonrpc="2.0", id=m["id"], error=dict(code=-32601, message="not supported")))
            elif m.get("method") == "session/update": self.updates.append(m["params"]["update"])
    def close(self):
        try: self.p.stdin.close(); self.p.wait(10)
        except Exception: self.p.kill(); self.p.wait()

def start(harness, work, state, sock, port, ctx, log):
    a = Acp(command(harness, work, state, sock, port, ctx), log)
    init = a.call("initialize", dict(protocolVersion=1, clientCapabilities=dict(fs=dict(readTextFile=False, writeTextFile=False), terminal=False)), 120)
    new = a.call("session/new", dict(cwd="/work", mcpServers=[]), 120)
    return a, init, new
