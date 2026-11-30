# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
"""Controller and execution nodes.

The controller (usually your laptop) holds the database and runs the coding agent.
An execution node (a GPU server, a Trainium VM, or the laptop itself) needs only
bash, an existing Python environment, and SSH access. Each node in af.json has:

    type      accelerator family: cuda, neuron, mps, or cpu
    subtype   the exact hardware, free text: gb10, h100, trn2, ...
    ssh       user@host, or an alias from ~/.ssh/config (omit for the controller itself)
    path      folder on the node where af stores scripts and logs
    activate  shell command that activates the node's existing environment
    python    interpreter to call after activation (default: python)

Each run gets its own folder under the execution path:

    <path>/runs/<name>/<script>   the exact script that ran
    <path>/runs/<name>/run.log    everything it printed
    <path>/runs/<name>/done       "<exit code> <seconds>", written when it finishes

Jobs start under nohup, so they keep running if the controller sleeps or the agent
session ends. `af wait` and `af sync` collect them later.
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path


TYPES = ("cuda", "neuron", "mps", "cpu")

# Run by the node's own Python: what interpreter, torch, and accelerator it actually sees.
PROBE = """
import platform, sys
out = {'host': platform.node(), 'python': platform.python_version(), 'exe': sys.executable}
try:
    import torch
except ImportError:
    out.update(torch='missing', kind='cpu', device='no torch')
else:
    out.update(torch=torch.__version__, kind='cpu', device=platform.machine())
    if torch.cuda.is_available():
        out.update(kind='cuda', device=torch.cuda.get_device_name(0))
    else:
        try:
            import torch_neuronx  # noqa: F401
        except ImportError:
            pass
        if hasattr(torch, 'neuron') and torch.neuron.is_available():
            out.update(kind='neuron', device=f'{torch.neuron.device_count()} NeuronCores')
        elif torch.backends.mps.is_available():
            out.update(kind='mps', device='Apple GPU')
for k, v in out.items():
    print(f'{k}={v}')
"""

# Readiness check, run on the node in one SSH call. Prints key=value lines.
CHECK = r"""
echo ssh=ok
if {activate} >/dev/null 2>&1; then echo env=ok; else echo env=fail; fi
{python} -c {probe} 2>/dev/null || echo python=fail
if mkdir -p {path} 2>/dev/null && test -w {path}; then echo path=writable; else echo path=fail; fi
out=$(cd {home} 2>/dev/null && test -f prepare.py && {python} prepare.py status 2>&1)
status=$(printf '%s\n' "$out" | grep '^data=' | tail -1)
if [ -n "$status" ]; then echo "$status"
elif printf '%s' "$out" | grep -q "invalid choice"; then echo data=unknown
else echo data=missing; fi
df -Pk {path} 2>/dev/null | awk 'NR==2 {{printf "disk_free_gb=%.0f\n", $4/1048576}}'
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "accel_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)"
  echo "accel_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)"
elif ls /dev/neuron0 >/dev/null 2>&1; then
  n=0  # processes holding the device, not counting monitoring tools
  for p in /proc/[0-9]*; do
    ls -l $p/fd 2>/dev/null | grep -q /dev/neuron || continue
    case "$(tr '\0' ' ' < $p/cmdline 2>/dev/null)" in *neuron-monitor*|*neuron-top*) ;; *) n=$((n+1));; esac
  done
  echo "accel_jobs=$n"
fi
"""

# Live state of one run, on the node.
STATUS = r"""
cd {rundir} 2>/dev/null || {{ echo state=missing; exit; }}
if test -f done; then echo state=finished
elif test -f pid && kill -0 "$(cat pid)" 2>/dev/null; then
  echo state=alive; echo "elapsed=$(ps -o etime= -p "$(cat pid)" | tr -d ' ')"
else echo state=gone; fi
echo "last=$(tail -n 1 run.log 2>/dev/null | tr -d '
' | cut -c1-120)"
"""


class ConnectionLost(RuntimeError):
    """The machine could not be reached (network or SSH), as opposed to a command failing there."""


def keyvalues(text: str) -> dict:
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


class Node:
    def __init__(self, name: str, spec: dict, root: Path, defaults: dict):
        self.checkpoint = defaults.get("checkpoint", "final.pt")
        self.task_file = defaults.get("task_file", "task.json")  # copied to the node as task.json
        self.dataset = defaults.get("dataset")                    # local dataset folder, if any
        self.name = name
        self.type = spec.get("type", "cpu")
        self.subtype = spec.get("subtype", "")
        if self.type not in TYPES:
            raise ValueError(f"node {name!r}: type must be one of {', '.join(TYPES)}")
        self.ssh = spec.get("ssh")
        self.env = spec.get("activate", "")
        if self.env and " " not in self.env.strip() and self.env.strip().endswith("activate"):
            self.env = "source " + self.env.strip()  # a bare path to a venv's activate script
        self.python = spec.get("python", "python" if self.ssh else "python3")
        self.command = spec.get("command", defaults.get("command", "{python} {script}"))
        self.files = defaults.get("files", [])
        # A training profile's files live in <path>/profiles/<name>/ on the node, so profiles never
        # mix; runs of every profile share <path>/runs/ (run names are unique).
        self.profile_dir = defaults.get("profile_dir", "")
        self.profile_files = defaults.get("profile_files") or []
        self.args = defaults.get("args", "")              # the profile's launch arguments here
        # without a path, a local node works in the project itself; with profiles, in ~/af/<project>
        self._dir = spec.get("path") or (None if (self.ssh or self.profile_dir) else str(root))
        self._reachable = None
        self.root = root

    # -- shell access ------------------------------------------------------
    def reachable(self) -> bool:
        """Quick SSH test, once per command. Execution nodes can be ephemeral VMs."""
        if self._reachable is None:
            self._reachable = not self.ssh or subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.ssh, "true"],
                capture_output=True).returncode == 0
        return self._reachable

    def sh(self, cmd: str, stdin: str | None = None, check: bool = True) -> str:
        argv = (["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                 "-o", "ServerAliveCountMax=4", self.ssh, cmd] if self.ssh else ["bash", "-c", cmd])
        p = subprocess.run(argv, input=stdin, text=True, capture_output=True)
        if check and p.returncode != 0:
            lines = p.stderr.strip().splitlines() or [f"exit code {p.returncode}"]
            if self.ssh and p.returncode == 255:   # ssh itself failed: the machine was not reached
                raise ConnectionLost(lines[-1][:200])
            raise RuntimeError(lines[-1][:200])
        return p.stdout

    @property
    def dir(self) -> str:
        if self._dir is None:
            self._dir = "~/af/" + self.root.name
        if self._dir.startswith("~"):  # resolve once, so paths can be quoted safely
            self._dir = self.sh("echo $HOME").strip() + self._dir[1:]
        return self._dir

    @property
    def home(self) -> str:
        """Where the profile's files are on the node (the execution path itself without profiles)."""
        return f"{self.dir}/{self.profile_dir}" if self.profile_dir else self.dir

    def rundir(self, run: str) -> str:
        return f"{self.dir}/runs/{run}"

    # -- lifecycle ---------------------------------------------------------
    def push(self) -> None:
        """Copy the profile's files (or, without profiles, task.json and helper files) to the node."""
        home = self.home
        self.sh(f"mkdir -p {shlex.quote(home)} {shlex.quote(self.dir + '/runs')}")
        target = f"{self.ssh}:{home}/" if self.ssh else f"{home}/"

        def rsync(base: Path, files: list[str]) -> None:
            if files:
                argv = ["rsync", "-az", "--partial", "--relative"]
                if self.ssh:
                    argv += ["-e", "ssh -o BatchMode=yes -o ConnectTimeout=15 "
                             "-o ServerAliveInterval=15 -o ServerAliveCountMax=4"]
                attempts = 3 if self.ssh else 1
                for attempt in range(attempts):
                    result = subprocess.run([*argv, *files, target], cwd=base, capture_output=True, text=True)
                    if result.returncode == 0:
                        break
                    # Retry a dropped SSH transport, not a missing file or a permission error.
                    if result.returncode == 255 and attempt + 1 < attempts:
                        time.sleep(2 * (attempt + 1))
                        continue
                    detail = (result.stderr or result.stdout or "no diagnostic output").strip()[-600:]
                    error = f"file transfer failed (rsync exit {result.returncode}): {detail}"
                    if self.ssh and result.returncode == 255:
                        raise ConnectionLost(error)
                    raise RuntimeError(error)

        if self.profile_dir:
            pd = self.profile_dir + "/"
            # the profile's own files keep their place in the profile folder; files it names from
            # the project (a tokenizer, a dataset) keep their project-relative path inside it
            rsync(self.root / self.profile_dir, [f[len(pd):] for f in self.profile_files if f.startswith(pd)])
            named = [f for f in self.profile_files if not f.startswith(pd)] + ([self.dataset] if self.dataset else [])
            rsync(self.root, [f for f in named if (self.root / f).exists()])
            same_folder = False
        else:
            same_folder = not self.ssh and Path(self.dir).resolve() == self.root.resolve()
            if not same_folder:
                rsync(self.root, [f for f in [*self.files, *([self.dataset] if self.dataset else [])]
                                  if (self.root / f).exists()])
        task = self.root / self.task_file
        if task.exists() and not (same_folder and self.task_file == "task.json"):
            self.sh(f"cat > {shlex.quote(home + '/task.json')}", stdin=task.read_text())

    def stream(self, args: str) -> int:
        """Run `python <args>` in the profile folder on the node, printing output as it arrives."""
        cmd = (f"cd {shlex.quote(self.home)} && {self.env + ' && ' if self.env else ''}"
               f"export PYTHONPATH=\"$PWD\" AF_RUNS={shlex.quote(self.dir + '/runs')} && {self.python} -u {args}")
        argv = ["ssh", "-o", "BatchMode=yes", self.ssh, cmd] if self.ssh else ["bash", "-c", cmd]
        return subprocess.run(argv).returncode

    def prepare(self) -> int:
        """Download and build the data on the node."""
        self.push()
        return self.stream("prepare.py setup")

    def generate(self, run: str, prompt: str, tokens: int, temperature: float) -> int:
        self.push()
        if self.ssh and not self.profile_dir and (self.root / "generate.py").exists():
            subprocess.run(["rsync", "-az", "generate.py", f"{self.ssh}:{self.dir}/"],
                           cwd=self.root, check=True, capture_output=True)
        return self.stream(f"generate.py {shlex.quote(run)} {shlex.quote(prompt)} "
                           f"--tokens {tokens} --temperature {temperature}")

    def space(self) -> dict:
        """Disk use under the execution path, in bytes: data, each run folder, its model."""
        d = shlex.quote(self.dir)
        out = self.sh(f"cd {d} 2>/dev/null || exit 0; "
                      f"echo \"datastatus $({self.env + ' && ' if self.env else ''}{self.python} prepare.py status 2>/dev/null | tail -1)\"; "
                      f"for r in runs/*/; do r=${{r%/}}; "
                      f"echo \"run ${{r#runs/}} $(du -sk $r | cut -f1) "
                      f"$( [ -f $r/{self.checkpoint} ] && du -k $r/{self.checkpoint} | cut -f1 || echo 0)\"; done; "
                      f"df -Pk . | awk 'NR==2 {{print \"free \" $4}}'")
        info = {"data": "", "runs": {}, "free": 0}
        for line in out.splitlines():
            parts = line.split()
            if parts[:1] == ["datastatus"]:
                info["data"] = line.split(" ", 1)[1].replace("data=", "") if " " in line else ""
            elif parts[:1] == ["run"] and len(parts) == 4 and parts[1] != "*":
                info["runs"][parts[1]] = (int(parts[2]) * 1024, int(parts[3]) * 1024)
            elif parts[:1] == ["free"]:
                info["free"] = int(parts[1]) * 1024
        return info

    def remove(self, relpaths) -> None:
        """Delete files or folders under the execution path (never outside it)."""
        safe = [shlex.quote(p) for p in relpaths if p and not p.startswith("/") and ".." not in p]
        if safe:
            self.sh(f"cd {shlex.quote(self.dir)} && rm -rf -- {' '.join(safe)}")

    def launch(self, run: str, script_name: str, script_text: str) -> None:
        rd = shlex.quote(self.rundir(run))
        self.push()
        self.sh(f"rm -rf {rd} && mkdir -p {rd} && cat > {rd}/{shlex.quote(script_name)}",
                stdin=script_text)
        rdir = self.rundir(run)
        cmd = self.command.format(python=self.python, script=f"{rdir}/{script_name}", run=run, args=self.args)
        if self.args and "{args}" not in self.command:
            cmd += " " + self.args
        log, done = shlex.quote(f"{rdir}/run.log"), shlex.quote(f"{rdir}/done")
        # The script runs from the profile folder (prepare.py, data, tokenizer are there), so that
        # folder is on the import path; the run's own files go to its run folder.
        # the node agent finds this workspace's runs without any setup: register its path, once
        roots = "$HOME/.config/autonomousfrontier/roots"
        register = (f"mkdir -p \"$HOME/.config/autonomousfrontier\" && "
                    f"(grep -qxF {shlex.quote(self.dir)} \"{roots}\" 2>/dev/null || "
                    f"echo {shlex.quote(self.dir)} >> \"{roots}\"); ")
        job = (f"{register}cd {shlex.quote(self.home)} && t0=$(date +%s) && "
               f"export PYTHONPATH=\"$PWD${{PYTHONPATH:+:$PYTHONPATH}}\" && "
               f"export PYTHONUNBUFFERED=1 AF_RUN={run} AF_RUN_DIR={shlex.quote(rdir)} AF_NODE_TYPE={self.type} "
               f"AF_NODE_SUBTYPE={shlex.quote(self.subtype)} && "
               f"( {self.env + ' && ' if self.env else ''}{cmd} ) > {log} 2>&1; "
               f"rc=$?; echo \"$rc $(( $(date +%s) - t0 ))\" > {done}")
        if self.ssh:
            self.sh(f"nohup setsid bash -c {shlex.quote(job)} > /dev/null 2>&1 < /dev/null & "
                    f"echo $! > {rd}/pid")
        else:  # `set -m` gives the job its own process group, so `af stop` can end all of it
            self.sh(f"set -m; nohup bash -c {shlex.quote(job)} > /dev/null 2>&1 < /dev/null & "
                    f"echo $! > {rd}/pid")

    def busy(self) -> str:
        """Training or Neuron compilation already running on this machine, from any workspace (or none)."""
        # the program being run (torchrun or neuronx-cc, directly or through python), never words in arguments
        prog = '"(^|[/])(torchrun|neuronx-cc)$"'
        return self.sh(f"ps -eo pid,args | awk '$2 ~ {prog} || ($2 ~ \"python\" && $3 ~ {prog})' "
                       "| cut -c1-140 | head -3 || true", check=False).strip()

    def poll(self, run: str):
        """(exit code, seconds) once the run has finished, else None."""
        out = self.sh(f"cat {shlex.quote(self.rundir(run))}/done 2>/dev/null || true").split()
        return (int(out[0]), float(out[1])) if len(out) == 2 else None

    def log(self, run: str, max_bytes: int = 200_000) -> str:
        return self.sh(f"tail -c {max_bytes} {shlex.quote(self.rundir(run))}/run.log 2>/dev/null || true")

    def check(self) -> dict:
        q = shlex.quote
        script = CHECK.format(activate=self.env or "true", python=self.python,
                              probe=q(PROBE), path=q(self.dir), home=q(self.home))
        return keyvalues(self.sh(script))

    def status(self, run: str) -> dict:
        return keyvalues(self.sh(STATUS.format(rundir=shlex.quote(self.rundir(run)))))

    def follow(self, run: str, lines: int) -> None:
        """Print the log as it grows; stops when the run's process exits (Linux nodes)."""
        rd = shlex.quote(self.rundir(run))
        if self.ssh:
            subprocess.run(["ssh", "-o", "BatchMode=yes", self.ssh,
                            f"tail -n {lines} -F --pid=$(cat {rd}/pid) {rd}/run.log"])
        else:
            subprocess.run(["tail", "-n", str(lines), "-F", f"{self.rundir(run)}/run.log"])

    def cancel(self, run: str) -> None:
        pid_file = f"{shlex.quote(self.rundir(run))}/pid"
        if self.ssh:
            self.sh(f"kill -TERM -- -$(cat {pid_file})", check=False)
        else:
            try:
                os.killpg(int(Path(self.rundir(run), "pid").read_text()), signal.SIGTERM)
            except (OSError, ValueError):
                pass
