"""Pinned repository tool transcript and answer checks for bench/serve_agent.py."""
import hashlib
import json
import subprocess

REVISION = "e792e7afcebee4a20c6cd62ef9adcb22706ad144"
FILES = """bench/hardware.cu bench/cpu.cpp bench/paired.py bench/pairs_report.py
bench/agent_report.py bench/audit_server.py bench/pressure.sh bench/serve_agent.py
bench/serve_context.py bench/serve_ids.py bench/serve_memory.py bench/serve_smoke.py
bench/sweep.py flake.nix src/dflash.patch src/dot.cpp src/main.cpp src/moe.patch
src/prepare.cpp src/profile.hpp src/server.cpp src/spec.hpp src/staging.cpp src/staging.hpp
tests/test_chat_bench.py tools/chat_bench.py tools/compare.py tools/model-paths.sh
tools/qwen tools/replay.py tools/serve""".split()
EXTRA = "bench/storage.py"
ANSWERS = {"repo": [9, 18080, 600], "tool": 3, "follow": 42, "edit": 16, "repeat": 16, "rewind": 8}


def load():
    return {name: subprocess.check_output(["git", "show", f"{REVISION}:{name}"]).decode()
            for name in [*FILES, EXTRA]}


def fingerprint(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def read_call(path, text, index):
    fn = dict(name="read_file", arguments=json.dumps({"path": path}))
    call = dict(id=f"call_{index:03d}", type="function", function=fn)
    return [dict(role="assistant", content="", tool_calls=[call]),
            dict(role="tool", tool_call_id=call["id"], content=text)]


def user(text):
    return dict(role="user", content=text)


def correct(label, content):
    try:
        value = json.loads(content)
    except ValueError:
        return False
    return json.dumps(value) == json.dumps(ANSWERS[label])


def conversation(files, ask):
    history = [user("Read the benchmark, build, inference and client files in this checkout "
                    "for a review of the runtime defaults. Do not run any code.")]
    for i, path in enumerate(FILES):
        history.extend(read_call(path, files[path], i))
    history += [dict(role="assistant", content="I have the source files."),
                user("Using those files, give the value of trials in bench/hardware.cu, the default "
                     "p.port in src/server.cpp, and the default --timeout in tools/chat_bench.py, "
                     "in that order. Reply with only a JSON array of three integers. No more tools.")]

    def answer(label, messages):
        msg, finish = ask(label, messages)
        if finish != "stop" or "tool_calls" in msg or not correct(label, msg["content"]):
            raise ValueError(f"{label}: expected {ANSWERS[label]} and natural stop")
        return msg

    history.append(answer("repo", history))
    result = read_call(EXTRA, files[EXTRA], len(FILES))

    def storage(question):
        return history + [user("Read bench/storage.py. " + question + " Reply with only the integer.")] + result

    tool = storage("What is the fio --runtime in seconds?")
    tool.append(answer("tool", tool))
    for label, question in (("follow", "What is fio's --randseed?"),
                            ("edit", "What is the largest iodepth tested for 4k random reads?"),
                            ("repeat", "What is the largest iodepth tested for 4k random reads?")):
        answer(label, tool + [user(f"In that same file, {question} Reply with only the integer. No tools.")])
    answer("rewind", storage("What iodepth does the sequential read use?"))
