"""Manual pilot lifecycle for Linux. Never contacts a non-loopback server."""
import csv
import json
import os
import re
import signal
import socket
import subprocess
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler

from admet_interpreter.common import digest, write_json
from admet_interpreter.llm import NoRedirect


def command(args, *, combined=False, env=None):
    completed = subprocess.run(args, check=True, text=True, capture_output=True, timeout=30, env=env)
    return completed.stdout + completed.stderr if combined else completed.stdout


def gpu_snapshot():
    fields = ("index", "uuid", "name", "memory.total", "memory.used", "utilization.gpu", "driver_version")
    inventory = command(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"])
    devices = []
    for row in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if len(row) != 7:
            raise RuntimeError("Unexpected nvidia-smi GPU inventory")
        devices.append(dict(zip(("index", "uuid", "name", "total_mib", "used_mib", "utilization", "driver_version"), row)))
    apps = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"])
    processes = []
    for row in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not row or row == ["No running processes found"]:
            continue
        if len(row) != 3 or not row[1].strip().isdigit():
            raise RuntimeError("Cannot establish GPU process occupancy")
        processes.append({"uuid": row[0].strip(), "pid": int(row[1]), "used_mib": row[2].strip()})
    return {"timestamp": time.time(), "devices": devices, "processes": processes}


def select_idle_gpus(config, snapshot, inherited=None):
    devices = snapshot["devices"]
    selected = []
    for identifier in config["gpu_ids"]:
        found = [gpu for gpu in devices if str(identifier) in (gpu["index"], gpu["uuid"])]
        if len(found) != 1:
            raise ValueError(f"Unknown or ambiguous GPU: {identifier}")
        gpu = found[0]
        if "V100" not in gpu["name"] or not 15000 <= int(gpu["total_mib"]) <= 17000:
            raise ValueError(f"Expected Tesla V100 16GB, got {gpu['name']} ({gpu['total_mib']} MiB)")
        if (int(gpu["used_mib"]) > config["max_idle_vram_mib"] or int(gpu["utilization"]) != 0
                or any(proc["uuid"] == gpu["uuid"] for proc in snapshot["processes"])):
            raise RuntimeError(f"GPU {gpu['index']} is occupied; choose another allocated idle GPU")
        selected.append(gpu)
    if len(selected) != 2 or len({gpu["uuid"] for gpu in selected}) != 2:
        raise ValueError("Select exactly two distinct GPUs")
    if inherited is not None:
        visible = set(inherited.split(","))
        if any(not ({gpu["index"], gpu["uuid"]} & visible) for gpu in selected):
            raise RuntimeError("Requested GPUs fall outside inherited CUDA_VISIBLE_DEVICES")
    return selected


def server_command(server, model):
    return [server["executable"], "--model", model["path"], "--alias", model["alias"],
            "--host", "127.0.0.1", "--port", str(server["port"]),
            "--ctx-size", str(server["context_size"]), "--parallel", str(server["parallel"]),
            "--n-gpu-layers", str(server["gpu_layers"]), "--split-mode", server["split_mode"],
            "--tensor-split", ",".join(str(x) for x in server["tensor_split"]),
            "--batch-size", str(server["batch_size"]), "--threads", str(server["threads"])] + (
                ["--jinja"] if server["jinja"] else []) + ["--no-context-shift"]


def verify_flags(help_text, args):
    missing = [flag for flag in args if flag.startswith("--") and not re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text)]
    if missing:
        raise RuntimeError(f"Installed llama-server does not advertise requested flags: {missing}")


def loopback_get(port, endpoint, timeout=3):
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(f"http://127.0.0.1:{port}{endpoint}", timeout=timeout) as response:
        return json.load(response)


def listener_inodes(table, port):
    local = f"0100007F:{port:04X}"
    return {fields[9] for line in table.splitlines()[1:] if len(fields := line.split()) > 9
            and fields[1] == local and fields[3] == "0A"}


def owns_loopback_listener(pid, port):
    try:
        inodes = listener_inodes(Path("/proc/net/tcp").read_text(), port)
        links = set()
        for fd in (Path("/proc") / str(pid) / "fd").iterdir():
            try:
                links.add(os.readlink(fd))
            except FileNotFoundError:
                continue
        return any(f"socket:[{inode}]" in links for inode in inodes)
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


def process_identity(pid):
    root = Path("/proc") / str(pid)
    stat = (root / "stat").read_text()
    fields = stat[stat.rfind(")") + 2:].split()
    if fields[0] == "Z":
        raise ProcessLookupError(pid)
    return {"pid": pid, "start_ticks": fields[19], "uid": root.stat().st_uid,
            "exe": str((root / "exe").resolve(strict=True)),
            "argv": [part.decode() for part in (root / "cmdline").read_bytes().split(b"\0") if part],
            "host": socket.gethostname(), "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def same_process(identity):
    try:
        return process_identity(identity["pid"]) == identity and identity["uid"] == os.getuid()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False


def stop_owned(run_dir, timeout):
    path = run_dir / "server_process.json"
    if not path.exists():
        return "not_started"
    identity = json.loads(path.read_text())
    if not same_process(identity):
        return "already_stopped_or_identity_changed"
    # pidfd prevents signaling a recycled PID between check and signal.
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        # Linux kernels without pidfd support require manual verified stop.
        raise RuntimeError("pidfd unavailable; use documented identity-verified manual stop")
    fd = os.pidfd_open(identity["pid"])
    try:
        if not same_process(identity):
            return "identity_changed"
        try:
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        except ProcessLookupError:
            return "already_stopped"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not same_process(identity):
                return "stopped"
            time.sleep(0.25)
        # No automatic SIGKILL; user retains control of a hung server.
        raise RuntimeError("Owned server did not stop after SIGTERM; inspect process and logs")
    finally:
        os.close(fd)


def preflight(server, model):
    if socket.gethostname().split(".")[0] != server["hostname"]:
        raise RuntimeError("Run server operations only on configured node")
    if not Path(server["executable"]).is_file() or not Path(model["path"]).is_file():
        raise FileNotFoundError("Server executable or GGUF not found")
    # Bind check refuses an existing service on our chosen port.
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", server["port"]))
        except OSError as exc:
            raise RuntimeError("Configured loopback port is not free") from exc
    args = server_command(server, model)
    snapshot = gpu_snapshot()
    selected = select_idle_gpus(server, snapshot, os.environ.get("CUDA_VISIBLE_DEVICES"))
    diagnostic_env = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    diagnostic_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    diagnostic_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in selected)
    help_text = command([server["executable"], "--help"], combined=True, env=diagnostic_env)
    verify_flags(help_text, args)
    version = command([server["executable"], "--version"], combined=True, env=diagnostic_env)
    if server["expected_commit"][:7] not in version:
        raise RuntimeError(f"Server build does not report configured commit prefix: {version.strip()}")
    return {"argv": args, "version": version, "help": help_text, "inventory": snapshot,
            "selected": selected, "binary_sha256": digest(Path(server["executable"])),
            "gguf_sha256": digest(Path(model["path"]))}


def sample_selected(run_dir, selected, pid, phase):
    snapshot = gpu_snapshot()
    uuids = {gpu["uuid"] for gpu in selected}
    devices = [gpu for gpu in snapshot["devices"] if gpu["uuid"] in uuids]
    processes = [proc for proc in snapshot["processes"] if proc["uuid"] in uuids]
    own = [proc for proc in processes if proc["pid"] == pid]
    foreign = [proc for proc in processes if proc["pid"] != pid]
    sample = {"timestamp": snapshot["timestamp"], "phase": phase, "devices": devices,
              "own_processes": own, "foreign_process_count": len(foreign)}
    with (run_dir / "gpu_samples.jsonl").open("a") as handle:
        handle.write(json.dumps(sample) + "\n")
    if len(devices) != 2 or foreign:
        raise RuntimeError("Selected GPU disappeared or became occupied by another process")
    return sample


def start_owned(server, model, run_dir):
    plan = preflight(server, model)
    plan["cuda_visible_devices"] = ",".join(gpu["uuid"] for gpu in plan["selected"])
    write_json(run_dir / "server_manifest.json", plan)
    # Re-check immediately after hashing the large GGUF.
    selected = select_idle_gpus(server, gpu_snapshot(), os.environ.get("CUDA_VISIBLE_DEVICES"))
    if [gpu["uuid"] for gpu in selected] != [gpu["uuid"] for gpu in plan["selected"]]:
        raise RuntimeError("GPU inventory changed")
    environment = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_ARG_")}
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(gpu["uuid"] for gpu in selected)
    with (run_dir / "server.log").open("x") as log:
        proc = subprocess.Popen(plan["argv"], env=environment, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        identity = process_identity(proc.pid)
        if identity["exe"] != str(Path(server["executable"]).resolve()) or identity["argv"] != plan["argv"]:
            raise RuntimeError("Spawned process does not match server command")
        write_json(run_dir / "server_process.json", identity)
        deadline = time.monotonic() + server["startup_timeout_seconds"]
        while time.monotonic() < deadline:
            if (run_dir / "stop.request").exists():
                raise RuntimeError("Stop requested")
            sample_selected(run_dir, selected, proc.pid, "startup")
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}; inspect server.log")
            if not owns_loopback_listener(proc.pid, server["port"]):
                time.sleep(1)
                continue
            try:
                health = loopback_get(server["port"], "/health")
                models = loopback_get(server["port"], "/v1/models")
                if health.get("status") == "ok" and any(item.get("id") == model["alias"] for item in models["data"]):
                    ready_sample = sample_selected(run_dir, selected, proc.pid, "ready")
                    if {p["uuid"] for p in ready_sample["own_processes"]} != {gpu["uuid"] for gpu in selected}:
                        raise RuntimeError("Cannot verify our server is using both selected GPUs")
                    write_json(run_dir / "connectivity.json", {"health": health, "models": models, "ready_sample": ready_sample})
                    return proc
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(1)
        raise TimeoutError("llama-server did not become ready with the expected model")
    except BaseException:
        if proc.poll() is None:
            proc.terminate()  # still our unreaped child
            try:
                proc.wait(timeout=server["stop_timeout_seconds"])
            except subprocess.TimeoutExpired:
                pass
        raise
