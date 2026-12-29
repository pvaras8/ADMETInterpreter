import errno
import os
from pathlib import Path
import select
import subprocess
import sys

import pytest

from admet_interpreter import state


@pytest.fixture
def local_root(tmp_path, monkeypatch):
    root = tmp_path / "local-xfs"
    root.mkdir(mode=0o700)
    monkeypatch.setenv(state.LOCK_ROOT_ENV, str(root))
    return root


def private_dir(root):
    return root / f"admet-interpreter-locks-{os.geteuid()}"


def test_lustre_enolck_is_avoided(tmp_path, local_root, monkeypatch):
    output = tmp_path / "lustre" / "runs"
    output.mkdir(parents=True)
    resource = output / ".llama_pilot.lock"
    # Simulate the old lock-file placement on Lustre, which returns ENOLCK.
    resource.touch()
    original_inode = resource.stat().st_ino
    real_flock = state.fcntl.flock

    def simulated_flock(fd, operation):
        if os.fstat(fd).st_ino == original_inode:
            raise OSError(errno.ENOLCK, "No locks available")
        return real_flock(fd, operation)

    monkeypatch.setattr(state.fcntl, "flock", simulated_flock)
    with resource.open("a+") as legacy:
        with pytest.raises(OSError) as exc:
            state.fcntl.flock(legacy.fileno(), state.fcntl.LOCK_EX | state.fcntl.LOCK_NB)
        assert exc.value.errno == errno.ENOLCK
    with state.run_lock(resource):
        files = list(private_dir(local_root).glob("*.lock"))
        assert len(files) == 1
        assert files[0].stat().st_ino != original_inode
        assert files[0].stat().st_mode & 0o777 == 0o600
        assert private_dir(local_root).stat().st_mode & 0o777 == 0o700
    assert resource.stat().st_ino == original_inode


def test_enolck_on_local_root_fails_closed(tmp_path, local_root, monkeypatch):
    resource = tmp_path / "lustre" / ".lock"

    def unavailable(*args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(state.fcntl, "flock", unavailable)
    with pytest.raises(OSError, match=state.LOCK_ROOT_ENV) as exc:
        with state.run_lock(resource):
            pytest.fail("Must not execute without a lock")
    assert exc.value.errno == errno.ENOLCK
    assert not resource.exists()


def test_concurrent_processes_share_stable_lock(tmp_path, local_root):
    output = tmp_path / "lustre" / "runs"
    output.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(output, target_is_directory=True)
    resource = output / ".llama_pilot.lock"
    contender = alias / ".llama_pilot.lock"
    script = """
import sys
from pathlib import Path
from admet_interpreter.state import run_lock
with run_lock(Path(sys.argv[1])):
    print("locked", flush=True)
    if len(sys.argv) > 2:
        sys.stdin.read()
"""
    env = os.environ.copy()
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = str(src)
    args = [sys.executable, "-c", script]
    holder = subprocess.Popen(
        args + [str(resource), "wait"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        readable, _, _ = select.select([holder.stdout], [], [], 10)
        assert readable, "Holder did not acquire the lock"
        assert holder.stdout.readline().strip() == "locked"
        first_lock = next(private_dir(local_root).glob("*.lock"))
        inode = first_lock.stat().st_ino
        blocked = subprocess.run(args + [str(contender)], capture_output=True, text=True, env=env, timeout=10)
        assert blocked.returncode != 0
        assert "Run is already active" in blocked.stderr
        assert "locked" not in blocked.stdout
        unrelated = subprocess.run(args + [str(output / ".other.lock")], capture_output=True, text=True, env=env, timeout=10)
        assert unrelated.returncode == 0
        assert unrelated.stdout.strip() == "locked"
        # Abrupt exits release the kernel lock without deleting its inode.
        holder.terminate()
        holder.wait(timeout=10)
        available = subprocess.run(args + [str(contender)], capture_output=True, text=True, env=env, timeout=10)
        assert available.returncode == 0
        assert available.stdout.strip() == "locked"
        assert first_lock.stat().st_ino == inode
        assert not resource.exists()
        assert not (output / ".other.lock").exists()
    finally:
        if holder.poll() is None:
            holder.kill()
        holder.communicate(timeout=10)


def test_refuse_nonprivate_directory(tmp_path, local_root):
    directory = private_dir(local_root)
    directory.mkdir()
    directory.chmod(0o755)
    with pytest.raises(PermissionError, match="0700"):
        with state.run_lock(tmp_path / ".lock"):
            pytest.fail("Insecure lock directory accepted")


def test_refuse_symlinked_lock_file(tmp_path, local_root):
    resource = tmp_path / "run.lock"
    with state.run_lock(resource):
        pass
    lock = private_dir(local_root) / state._lock_name(resource)
    lock.unlink()
    target = tmp_path / "unrelated"
    target.write_text("unchanged")
    lock.symlink_to(target)
    with pytest.raises(OSError):
        with state.run_lock(resource):
            pytest.fail("Symlink accepted")
    assert target.read_text() == "unchanged"


def test_default_root_is_tmp(monkeypatch, tmp_path):
    monkeypatch.delenv(state.LOCK_ROOT_ENV, raising=False)
    assert state.DEFAULT_LOCK_ROOT == "/tmp"
    resource = tmp_path / ".lock"
    # Explicit root overrides the default without touching the result path.
    with state.run_lock(resource, lock_root=tmp_path):
        assert (private_dir(tmp_path) / state._lock_name(resource)).is_file()
    assert not resource.exists()
