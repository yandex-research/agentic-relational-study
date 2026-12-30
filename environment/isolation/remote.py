"""Trusted SSH bootstrap. Only the sandboxed process reads tool requests."""

import ctypes as C
import json
import os
import re
import selectors
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from pathlib import Path

import internet

lib = C.CDLL(None, use_errno=True)
RO, NOSUID, NODEV, NOEXEC, REMOUNT, BIND = 1, 2, 4, 8, 32, 4096


def check(value, detail):
    if value < 0:
        err = C.get_errno()
        raise OSError(err, os.strerror(err), detail)


def mount(src, dest, kind=None, flags=0, options=None):
    def b(x):
        return os.fsencode(x) if x else None

    check(lib.mount(b(src), b(dest), b(kind), C.c_ulong(flags), b(options)), str(dest))


def bind(src, dest, *, writable=False, device=False):
    if Path(src).is_dir():
        dest.mkdir(parents=True, exist_ok=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    mount(src, dest, flags=BIND)
    flags = NOSUID | (0 if device else NODEV) | (0 if writable else RO)
    inherited = os.statvfs(dest).f_flag & (os.ST_NOEXEC | os.ST_NODEV | os.ST_NOSUID)
    mount(None, dest, flags=BIND | REMOUNT | flags | inherited)


def restrict():
    # Clear the capability bounding set BEFORE giving up effective capabilities.
    for cap in range(64):
        if lib.prctl(24, cap, 0, 0, 0) < 0 and C.get_errno() != 22:
            check(-1, "drop capability")
    check(lib.prctl(38, 1, 0, 0, 0), "no_new_privs")
    header = (C.c_uint32 * 2)(0x20080522, 0)
    check(lib.capset(header, (C.c_uint32 * 6)()), "capset")
    check(lib.prctl(4, 0, 0, 0, 0), "non-dumpable supervisor")
    sc = C.CDLL("libseccomp.so.2")
    sc.seccomp_init.restype = C.c_void_p
    ctx = C.c_void_p(sc.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp_init failed")
    deny = 0x50001  # EPERM
    for name in (
        "unshare",
        "setns",
        "mount",
        "umount2",
        "pivot_root",
        "chroot",
        "ptrace",
        "process_vm_writev",
        "process_vm_readv",
        "keyctl",
        "add_key",
        "request_key",
        "bpf",
        "perf_event_open",
        "open_by_handle_at",
        "io_uring_setup",
        "kexec_load",
        "userfaultfd",
    ):
        nr = sc.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or sc.seccomp_rule_add(ctx, deny, nr, 0):
            raise RuntimeError("cannot restrict " + name)
    # Return ENOSYS for clone3 so glibc uses clone for ordinary threads.
    if sc.seccomp_rule_add(ctx, 0x50026, sc.seccomp_syscall_resolve_name(b"clone3"), 0):
        raise RuntimeError("clone3 filter")

    class Compare(C.Structure):
        _fields_ = [
            ("arg", C.c_uint),
            ("op", C.c_int),
            ("a", C.c_uint64),
            ("b", C.c_uint64),
        ]

    for name, cmp in [
        (b"clone", Compare(0, 7, 0x10000000, 0x10000000)),
        # Only loopback exists. Allow AF_UNIX and AF_INET, block other families.
        (b"socket", Compare(0, 6, socket.AF_INET + 1, 0)),
    ]:
        if sc.seccomp_rule_add_array(
            ctx, deny, sc.seccomp_syscall_resolve_name(name), 1, C.byref(cmp)
        ):
            raise RuntimeError("namespace or socket filter")
    if sc.seccomp_load(ctx):
        raise RuntimeError("seccomp_load failed")
    sc.seccomp_release(ctx)


def external_driver(gpu):
    return gpu is not None and Path("/libcuda-dir/lib64/libcuda.so.1").is_file()


def isolate(root, work, kit, gpu, channel, offline):
    if os.getpid() != 1 or os.getuid() != 0:
        raise RuntimeError("missing private namespaces")
    sp.run(["/usr/sbin/ip", "link", "set", "lo", "up"], check=True)
    with socket.socket(fileno=channel) as control:
        if not offline:
            internet.send_listener(control)
    check(lib.sethostname(b"worker", 6), "hostname")
    nested = Path("/usr/libexec/underdeep").exists()
    mount("tmpfs", root, "tmpfs", NOSUID | NODEV, "size=32m,mode=755")
    for p in (
        "usr/bin",
        "usr/lib",
        "usr/lib64",
        "usr/include",
        "usr/libexec",
        "usr/share",
        "etc/ld.so.cache",
        "etc/fonts",
        "etc/ssl/certs/ca-certificates.crt",
        "etc/localtime",
    ):
        if p == "usr/libexec" and nested:
            continue
        if Path("/" + p).exists():
            bind("/" + p, root / p)
    for p in ("bin", "lib", "lib64"):
        (root / p).symlink_to("usr/" + p)
    for p in ("work", "input", "proc", "dev", "tmp", "run", "sys", "old", "etc"):
        (root / p).mkdir(exist_ok=True)
    (root / "etc/passwd").write_text("worker:x:0:0:worker:/work:/bin/bash\n")
    (root / "etc/group").write_text("worker:x:0:\n")
    (root / "etc/hosts").write_text("127.0.0.1 localhost worker\n")
    bind(work, root / "work", writable=True)
    bind(kit, root / "input")
    if external_driver(gpu):
        for directory in ("libcuda-dir/lib64", "nvidia-tools-dir/bin", "nvidia-tools-dir/lib64"):
            bind("/" + directory, root / directory)
    for dev in ["null", "zero", "random", "urandom"] + (
        ["nvidiactl", "nvidia-uvm", "nvidia" + str(gpu)] if gpu is not None else []
    ):
        bind("/dev/" + dev, root / "dev" / dev, writable=True, device=True)
    for dest, size in (("dev/shm", "16g"), ("tmp", "16g")):
        (root / dest).mkdir(exist_ok=True)
        mount("tmpfs", root / dest, "tmpfs", NOSUID | NODEV, "mode=1777,size=" + size)
    if (root / "input/models/hub").exists():
        (root / "tmp/hub").mkdir()
        repo = "models--nvidia--Kumo-Tabular"
        (root / "tmp/hub" / repo).symlink_to("/input/models/hub/" + repo)
    for name, target in (
        ("fd", "/proc/self/fd"),
        ("stdin", "fd/0"),
        ("stdout", "fd/1"),
        ("stderr", "fd/2"),
    ):
        (root / "dev" / name).symlink_to(target)
    if nested:
        # A nested workspace cannot mount procfs. Never expose its process tree.
        # Numerical libraries need the kernel's hardware and memory counters.
        for item in ("cpuinfo", "meminfo", "stat", "version", "uptime", "loadavg", "devices"):
            bind("/proc/" + item, root / "proc" / item)
        bind("/proc/self/net/dev", root / "proc/net/dev")
        (root / "proc/driver").mkdir()
    else:
        mount("proc", root / "proc", "proc", NOSUID | NOEXEC | NODEV | RO)
    for name in (
        "sys",
        "sysrq-trigger",
        "keys",
        "kcore",
        "kmsg",
        "interrupts",
        "timer_list",
        "scsi",
        "bus",
        "irq",
        "fs",
        "acpi",
        "asound",
        "cmdline",
        "modules",
        "kallsyms",
        "config.gz",
        "partitions",
        "diskstats",
        "pressure",
    ):
        target = root / "proc" / name
        if target.is_dir():
            mount("tmpfs", target, "tmpfs", RO | NOSUID | NODEV | NOEXEC, "size=4k")
        elif target.exists():
            mount("/dev/null", target, flags=BIND)
    if gpu is None:
        mount(
            "tmpfs",
            root / "proc/driver",
            "tmpfs",
            RO | NOSUID | NODEV | NOEXEC,
            "size=4k",
        )
    if gpu is not None:
        for name in ("nvidia", "nvidia_uvm"):
            path = Path("/sys/module") / name / "initstate"
            bind(path, root / path.relative_to("/"))
        driver = root / "proc/driver"
        mount("tmpfs", driver, "tmpfs", NOSUID | NODEV | NOEXEC, "size=1m")
        for f in ("params", "version", "registry"):
            bind("/proc/driver/nvidia/" + f, driver / "nvidia" / f)
        for f in Path("/proc/driver/nvidia/gpus").glob("*/information"):
            if int(re.search(r"Device Minor:\s*(\d+)", f.read_text())[1]) == gpu:
                bind(f, driver / "nvidia/gpus" / f.parent.name / "information")
        mount(None, driver, flags=REMOUNT | NOSUID | NODEV | NOEXEC | RO)
    if nested:
        import devproc
        proc_handles = (os.open("/dev/fuse", os.O_RDWR),
                        os.open("/proc", os.O_RDONLY | os.O_DIRECTORY),
                        os.open(root / "proc", os.O_RDONLY | os.O_DIRECTORY))
    os.chdir(root)
    # x86_64 SYS_pivot_root. Detach the host root before starting any tools.
    check(lib.syscall(155, b".", b"old"), "pivot_root")
    os.chdir("/")
    check(lib.umount2(b"/old", 2), "detach old root")
    os.rmdir("/old")
    mount(None, "/", flags=REMOUNT | NOSUID | NODEV | RO)
    if nested:
        devproc.attach(proc_handles, mount, restrict)
    os.chdir("/work")
    os.closerange(3, 1048576)
    restrict()


def operate(req):
    op = req["op"]
    if op == "bash":
        timeout = min(28800, max(0.1, float(req.get("timeout", 28800))))
        with tempfile.TemporaryFile(dir="/tmp") as log:
            proc = sp.Popen(
                ["/bin/bash", "--noprofile", "--norc", "-c", req["command"]],
                stdin=sp.DEVNULL,
                stdout=log,
                stderr=sp.STDOUT,
                start_new_session=True,
            )
            try:
                status = proc.wait(timeout)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise TimeoutError("shell deadline exceeded")
            size = os.fstat(log.fileno()).st_size
            tail = os.pread(log.fileno(), 65536, max(0, size - 65536))
            return {
                "text": ("[last 64 KiB]\n" if size > 65536 else "")
                + tail.decode(errors="replace"),
                "status": status,
            }
    p = Path(req["path"]).expanduser().resolve()
    allowed = ["/work", "/tmp", "/dev/shm"]
    if op == "read":
        allowed.append("/input")
    if not any(p.is_relative_to(root) for root in allowed):
        raise PermissionError("outside tool workspace")
    if op == "write":
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(req["content"])
        return {"text": "Written"}
    if not p.is_file() or p.stat().st_size > 16 * 1024**2:
        raise ValueError("Expected a regular file up to 16 MiB")
    text = p.read_text()
    if op == "read":
        offset = max(0, int(req.get("offset", 1)) - 1)
        limit = max(1, int(req.get("limit", 2000)))
        lines = text.splitlines(keepends=True)
        result = "".join(lines[offset : offset + limit])
        return {
            "text": result[:65536]
            + (
                "\n[truncated]"
                if len(result) > 65536 or offset + limit < len(lines)
                else ""
            )
        }
    if op != "edit" or not req["edits"]:
        raise ValueError("invalid operation")
    changes = []
    for edit in req["edits"]:
        old = edit["oldText"]
        if not old or text.count(old) != 1:
            raise ValueError("each oldText must occur exactly once")
        i = text.index(old)
        changes.append((i, i + len(old), edit["newText"]))
    edge = len(text)
    for start, end, new in sorted(changes, reverse=True):
        if end > edge:
            raise ValueError("overlapping edits")
        text = text[:start] + new + text[end:]
        edge = start
    p.write_text(text)
    return {"text": "Edited"}


def serve(argv):
    print(json.dumps({"ready": True}), flush=True)
    if argv is not None:
        # A single offline entry point for the entire submission. Keep its output
        # separate from the trusted control pipe and the final predictions.
        if sys.stdin.buffer.readline() != b"start\n":
            raise RuntimeError("evaluation not started")
        with open("evaluation.log", "xb") as log:
            try:
                code = sp.call(argv, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT)
            except OSError as exc:
                log.write(str(exc).encode())
                code = 127
        print(json.dumps({"exitCode": code}), flush=True)
        return
    for line in sys.stdin.buffer:
        try:
            result = operate(json.loads(line))
        except (
            OSError,
            ValueError,
            RuntimeError,
            TypeError,
            KeyError,
            OverflowError,
        ) as exc:
            result = {"error": str(exc)}
        print(json.dumps(result), flush=True)
        while True:
            try:
                if not os.waitpid(-1, os.WNOHANG)[0]:
                    break
            except ChildProcessError:
                break


def reserve_gpu(index):
    if index is None:
        return None, None, None
    if type(index) is not int or index not in range(8):
        raise ValueError("invalid GPU index")
    raw = sp.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    uuid, used, util = raw.strip().split(", ")
    if not re.fullmatch("GPU-[0-9a-f-]+", uuid):
        raise ValueError("unexpected device UUID")
    guard = socket.socket(socket.AF_UNIX)
    guard.bind("\0pi-worker-" + uuid)
    jobs = sp.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-compute-apps=pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if jobs.strip() or int(used) > 256 or int(util) != 0:
        raise RuntimeError("GPU is busy")
    for p in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        info = p.read_text()
        if uuid in info:
            minor = int(re.search(r"Device Minor:\s*(\d+)", info)[1])
            return guard, minor, uuid
    raise RuntimeError("GPU UUID does not match a device")


class DeadlineExpired(Exception):
    pass


def expire(signum, frame):
    raise DeadlineExpired


def supervise(child, listener, limit_ms, *, evaluation):
    if evaluation:
        if not json.loads(child.stdout.readline()).get("ready"):
            raise RuntimeError("evaluation setup failed")
        print(json.dumps({"ready": True}), flush=True)
    if sys.stdin.buffer.readline() != b"start\n":
        raise RuntimeError("worker not started")
    if evaluation:
        # All inputs are local once the operator starts an offline pass.
        # The host timer and result file remain authoritative if SSH drops.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    # This timer lives on the host, outside the PID namespace and independent
    # of the Mac, the HTTPS relay, and per-command timeouts.
    signal.signal(signal.SIGALRM, expire)
    start = time.monotonic()
    result = {"status": "closed"}
    try:
        signal.setitimer(signal.ITIMER_REAL, limit_ms / 1000)
        if evaluation:
            child.stdin.write(b"start\n")
            child.stdin.flush()
            code = json.loads(child.stdout.readline())["exitCode"]
            result = {
                "status": "completed" if code == 0 else "failed",
                "exitCode": code,
            }
        else:
            print(json.dumps({"started": True}), flush=True)
            relay(child, listener)
    except DeadlineExpired:
        result = {"status": "timeout"}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    elapsed = time.monotonic() - start
    if elapsed >= limit_ms / 1000:
        result = {"status": "timeout"}
    return {**result, "elapsedMs": round(elapsed * 1000)}


def start(config, source):
    os.umask(0o077)
    home = Path.home()
    if home.resolve(strict=True) != home or not home.is_dir():
        raise ValueError("expected a local home directory")
    study = home / "agentic-relational-study"
    runs = study / "runs"
    for folder in (study, runs):
        folder.mkdir(mode=0o700, exist_ok=True)
        if (
            folder.is_symlink()
            or folder.stat().st_uid != os.getuid()
            or folder.stat().st_mode & 0o077
        ):
            raise PermissionError(f"expected a private, owned directory at {folder}")
    os.chdir(study)
    testing = config["test"] is True
    phase = config["phase"]
    evaluation = phase == "evaluation"
    limit_ms = config["limitMs"]
    if (
        phase not in ("development", "evaluation")
        or type(limit_ms) is not int
        or limit_ms <= 0
    ):
        raise ValueError("invalid deadline")
    argv = config.get("argv")
    if evaluation != (argv is not None):
        raise ValueError("wrong worker mode")
    if not testing or config.get("input"):
        kit = Path(config["input"]).expanduser()
        if (
            kit.parent.parent != study / "kits"
            or kit.name != "input"
            or not re.fullmatch(r"[a-zA-Z0-9_-]+", kit.parent.name)
            or kit.resolve(strict=True) != kit
            or not kit.is_dir()
        ):
            raise ValueError("expected ~/agentic-relational-study/kits/<id>/input")
    # Single-task inputs have no outbound relay, including during development.
    offline = evaluation or bool(
        config.get("input") and kit.parent.name.startswith("single-")
    )
    if not offline:
        internet.configure(**config.get("network", {}))
    guard, gpu, uuid = reserve_gpu(config.get("gpu"))
    # Keep the working tree separate from the sandbox supervisor and input kit.
    base = Path(tempfile.mkdtemp(prefix="pi-", dir=runs))
    try:
        work = base / "work"
        work.mkdir()
        if testing and not config.get("input"):
            kit = base / "input"
            kit.mkdir()
            (kit / "fixture").write_text("public fixture")
            (base / "outside").write_text(os.urandom(16).hex())
        with tempfile.TemporaryDirectory(prefix="isolate-", dir=base) as private:
            root = Path(private) / "root"
            root.mkdir()
            script = Path(private) / "init.py"
            script.write_text(source)
            env = {
                "PATH": "/input/venv/bin:/usr/bin:/bin",
                "HOME": "/work",
                "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
                "GIT_SSL_CAINFO": "/etc/ssl/certs/ca-certificates.crt",
                "USER": "worker",
                "LANG": "C.UTF-8",
                "TMPDIR": "/tmp",
                "PYTHONNOUSERSITE": "1",
                "RELBENCH_CACHE_DIR": "/input/relbench",
                "TABPFN_MODEL_CACHE_DIR": "/input/models/tabpfn",
                "TABPFN_DISABLE_TELEMETRY": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_CACHE": "/tmp/hub",
                "CUDA_VISIBLE_DEVICES": "" if gpu is None else "0",
                "OPENBLAS_NUM_THREADS": "12",
                "OMP_NUM_THREADS": "12",
                "MKL_NUM_THREADS": "12",
            }
            if external_driver(gpu):
                env["PATH"] = "/nvidia-tools-dir/bin:" + env["PATH"]
                env["LD_LIBRARY_PATH"] = "/libcuda-dir/lib64:/nvidia-tools-dir/lib64"
                # GCC also needs the driver at link time when a submission
                # supplies its own search path for Triton.
                env["LIBRARY_PATH"] = "/libcuda-dir/lib64"
                env["TRITON_LIBCUDA_PATH"] = "/libcuda-dir/lib64"
            if offline:
                env.update(HF_HUB_OFFLINE="1")
                if evaluation:
                    env["EVALUATION_SEED"] = str(config["seed"])
            else:
                env.update(HTTPS_PROXY=internet.PROXY, https_proxy=internet.PROXY)
            # No SSH credentials or inherited user environment enter the child.
            args = [
                "unshare",
                "--user",
                "--map-root-user",
                "--mount",
                "--propagation",
                "private",
                "--pid",
                "--fork",
                "--kill-child=KILL",
                "--net",
                "--ipc",
                "--uts",
                "/usr/bin/python3",
                "-I",
                "-S",
                str(script),
            ]
            print(
                json.dumps(
                    {
                        "base": str(base),
                        "phase": phase,
                        "limitMs": limit_ms,
                        "minor": gpu,
                        "uuid": uuid,
                        "offline": offline,
                        "parent": os.getpid(),
                    }
                ),
                flush=True,
            )
            parent, sender = socket.socketpair()
            with (
                parent,
                sender,
                sp.Popen(
                    args,
                    env=env,
                    stdin=sp.PIPE,
                    stdout=sp.PIPE if evaluation else None,
                    close_fds=True,
                    pass_fds=(sender.fileno(),),
                ) as child,
            ):
                try:
                    params = [
                        str(root),
                        str(work),
                        str(kit),
                        gpu,
                        sender.fileno(),
                        argv,
                        offline,
                    ]
                    sender.close()
                    child.stdin.write((json.dumps(params) + "\n").encode())
                    child.stdin.flush()
                    if offline:
                        parent.close()
                        result = supervise(child, None, limit_ms, evaluation=evaluation)
                    else:
                        with internet.receive_listener(parent) as listener:
                            parent.close()
                            result = supervise(child, listener, limit_ms, evaluation=False)
                finally:
                    # unshare --kill-child kills namespace PID 1 and all descendants,
                    # including detached processes and jobs that ignore SIGTERM.
                    if child.poll() is None:
                        child.kill()
                    child.wait()
                result.update(phase=phase, limitMs=limit_ms)
                if offline:
                    result["input"] = str(kit)
                if testing:
                    result["fixture"] = True
                (base / "result.json").write_text(json.dumps(result) + "\n")
                if evaluation:
                    try:
                        print(json.dumps(result), flush=True)
                    except BrokenPipeError:
                        # The client can retrieve result.json after reconnecting.
                        with open(os.devnull, "wb") as sink:
                            os.dup2(sink.fileno(), sys.stdout.fileno())
                elif result["status"] == "timeout":
                    raise SystemExit(124)
    finally:
        if testing and not config.get("keepFixture"):
            shutil.rmtree(base)
        if guard:
            guard.close()


def relay(child, listener):
    slots = threading.BoundedSemaphore(16)
    with selectors.DefaultSelector() as selector:
        selector.register(sys.stdin.buffer, selectors.EVENT_READ)
        if listener is not None:
            selector.register(listener, selectors.EVENT_READ)
        while child.poll() is None:
            for key, _ in selector.select(0.5):
                if key.fileobj is listener:
                    internet.accept_connection(listener, slots)
                else:
                    chunk = os.read(0, 65536)
                    if not chunk:
                        return
                    child.stdin.write(chunk)
                    child.stdin.flush()


if __name__ == "__main__" and sys.argv[0].endswith("/init.py"):
    root, work, kit, gpu, channel, argv, offline = json.loads(sys.stdin.buffer.readline())
    isolate(Path(root), Path(work), Path(kit), gpu, channel, offline)
    serve(argv)
