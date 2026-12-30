"""Minimal process info for nested Linux workspaces without a private procfs.

The FUSE server runs inside the sandbox, with the same dropped privileges.
It can see a pinned proc descriptor but rejects every PID outside the worker's
PID namespace before reading any process data. Never forward an arbitrary path.
"""
import errno
import os
import re
import stat
import struct
from contextlib import contextmanager

DIR, FILE, LINK = stat.S_IFDIR | 0o555, stat.S_IFREG | 0o444, stat.S_IFLNK | 0o777
COMM = stat.S_IFREG | 0o644
COLUMNS = ("cmdline", "comm", "exe", "maps", "ns", "stat", "statm", "status", "task")
pack, unpack = struct.pack, struct.unpack_from


def missing():
    raise FileNotFoundError(errno.ENOENT, "not exposed")


def fixed_files(descriptor):
    # This directory was assembled inside the sandbox before mounting FUSE.
    # It contains only the counters and GPU driver files selected by isolate().
    items = {}

    def add(fd, prefix):
        for name in os.listdir(fd):
            path = prefix + (name,)
            if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                items[path] = DIR
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    add(child, path)
                finally:
                    os.close(child)
            else:
                items[path] = FILE

    add(descriptor, ())
    return items


def readfile(fd, item):
    with os.fdopen(os.open(item, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as f:
        return f.read(16 * 1024 * 1024)


class View:
    def __init__(self, server, hardware):
        self.server = server
        self.hardware = hardware
        self.fixed = fixed_files(hardware)
        self.namespace = os.readlink("self/ns/pid", dir_fd=server)
        self.pid_map = {}
        self.names = {}

    def identify(self, fd):
        # The fd pins the task, even if a PID gets reused during the check.
        if os.readlink("ns/pid", dir_fd=fd) != self.namespace:
            missing()
        status = readfile(fd, "status")
        ids = re.search(rb"^NSpid:\s*([0-9 \t]+)$", status, re.M)[1].split()
        group = re.search(rb"^NStgid:\s*([0-9 \t]+)$", status, re.M)[1].split()
        if len(ids) != 2 or int(group[-1]) <= os.getpid():
            missing()
        return int(ids[-1]), int(group[-1])

    @contextmanager
    def directory(self, base, number):
        fd = os.open(str(int(number)), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=base)
        try:
            yield fd
        finally:
            os.close(fd)

    def scan(self, threads=False):
        self.pid_map.clear()
        for pid in os.listdir(self.server):
            if not pid.isdecimal():
                continue
            try:
                with self.directory(self.server, pid) as fd:
                    local, group = self.identify(fd)
                    self.pid_map[local] = (pid, group)
                    if threads:
                        task = os.open("task", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                        try:
                            tids = os.listdir(task)
                        finally:
                            os.close(task)
                        for tid in tids:
                            with self.directory(self.server, tid) as child:
                                key, owner = self.identify(child)
                                if owner == group:
                                    self.pid_map[key] = (tid, owner)
            except OSError:
                continue

    @contextmanager
    def process(self, key, *, thread=False):
        if key <= 2:
            missing()
        if key not in self.pid_map:
            self.scan(thread)
        if key not in self.pid_map:
            missing()
        with self.directory(self.server, self.pid_map[key][0]) as fd:
            local, group = self.identify(fd)
            if local != key or (not thread and key != group):
                missing()
            yield fd, group

    def local(self, number):
        if int(number) <= 0:
            return number
        # Map the sandbox init process, whose own files are not visible, to 1.
        for key, (outer, _) in self.pid_map.items():
            if int(outer) == int(number):
                return str(key).encode()
        return b"1"

    def inspect(self, path, caller, op="stat"):
        if not path:
            if op == "list":
                self.scan()
                return [p[0] for p in self.fixed if len(p) == 1] + ["self"] + [
                    str(pid) for pid in self.pid_map
                ]
            return DIR
        if path in self.fixed:
            if op == "list":
                return [p[-1] for p in self.fixed if p[:-1] == path]
            if op == "read":
                return readfile(self.hardware, "/".join(path))
            return self.fixed[path]
        if path == ("self",):
            if op == "read":
                with self.process(caller, thread=True) as (_, group):
                    return str(group).encode()
            return LINK
        if not path[0].isdecimal():
            missing()
        pid = int(path[0])
        with self.process(pid) as (fd, _):
            if len(path) == 1:
                return COLUMNS if op == "list" else DIR
            field = path[1]
            if field not in COLUMNS:
                missing()
            if field == "ns":
                if len(path) == 2:
                    return ["pid"] if op == "list" else DIR
                if path[2:] == ("pid",):
                    return self.namespace.encode() if op == "read" else LINK
                missing()
            if field == "task":
                if len(path) == 2:
                    if op == "list":
                        self.scan(True)
                        return [str(t) for t, (_, owner) in self.pid_map.items() if owner == pid]
                    return DIR
                if not path[2].isdecimal():
                    missing()
                tid = int(path[2])
                with self.process(tid, thread=True) as (td, owner):
                    if owner != pid:
                        missing()
                    if len(path) == 3:
                        return ["comm"] if op == "list" else DIR
                    if path[3:] == ("comm",):
                        if op == "read":
                            return self.names.get(tid, readfile(td, "comm"))
                        return COMM
                missing()
            if len(path) != 2:
                missing()
            if field == "exe":
                return os.readlink(b"exe", dir_fd=fd) if op == "read" else LINK
            if op == "read":
                data = readfile(fd, field)
                if field == "status":
                    data = re.sub(rb"(?m)^(NSpid|NStgid|NSsid|NSpgid):\s*\d+[ \t]+", rb"\1:\t", data)
                    data = re.sub(rb"(?m)^(Pid|Tgid):[ \t]*\d+", rb"\1:\t" + str(pid).encode(), data)
                    data = re.sub(rb"(?m)^PPid:[ \t]*(\d+)", lambda m: b"PPid:\t" + self.local(m[1]), data)
                if field == "stat":
                    title, sep, fields = data.rpartition(b") ")
                    columns = fields.split(b" ")
                    for i in (1, 2, 3, 5):  # parent, group, session, terminal group
                        columns[i] = self.local(columns[i])
                    data = str(pid).encode() + b" " + title.partition(b" ")[2] + sep + b" ".join(columns)
                return data
            return FILE

    def name_thread(self, path, caller, value):
        # CUDA gives its helper threads a name. Save it only in this private
        # view. The service never opens a kernel file for writing.
        if self.inspect(path, caller) != COMM:
            raise OSError(errno.EROFS, "read-only")
        with self.process(caller, thread=True) as (_, group):
            if int(path[0]) != group:
                raise PermissionError(errno.EACCES, "foreign thread")
            self.names[int(path[2])] = value[:15].rstrip(b"\0\n") + b"\n"


# Linux FUSE 7.26, include/uapi/linux/fuse.h. Direct I/O and zero cache
# lifetimes matter for the caller-specific "self" link and changing mappings.
def serve(fd, view):
    paths = {1: ()}
    index = {(): 1}
    handles = {}
    next_handle = 1

    def inode(path):
        if path not in index:
            index[path] = len(paths) + 1
            paths[index[path]] = path
        return index[path]

    def attr(path, caller):
        mode = view.inspect(path, caller)
        return pack("=6Q10I", inode(path), 0, 0, 0, 0, 0, 0, 0, 0, mode, 2 if mode == DIR else 1, 0, 0, 0, 4096, 0)

    def answer(op, node, caller, body):
        nonlocal next_handle
        path = paths[node]
        if op == 1:  # LOOKUP
            name = body.partition(b"\0")[0].decode("ascii")
            if not name or "/" in name or name in (".", ".."):
                missing()
            path = path + (name,)
            info = attr(path, caller)
            return pack("=4Q2I", inode(path), 1, 0, 0, 0, 0) + info
        if op in (3, 4):  # GETATTR, SETATTR (O_TRUNC)
            if op == 4:
                view.name_thread(path, caller, b"")
            return bytes(16) + attr(path, caller)
        if op == 5:  # READLINK
            return view.inspect(path, caller, "read")
        if op in (14, 27):  # OPEN, OPENDIR
            mode = view.inspect(path, caller)
            if op == 14 and unpack("=I", body)[0] & os.O_ACCMODE:
                view.name_thread(path, caller, b"")
            if mode == DIR:
                content = view.inspect(path, caller, "list")
            else:
                content = view.inspect(path, caller, "read")
            handle = next_handle
            next_handle += 1
            handles[handle] = content
            return pack("=QII", handle, 0 if mode == DIR else 1, 0)
        if op in (15, 16, 28):  # READ, WRITE, READDIR
            handle, offset, length = unpack("=QQI", body)
            content = handles[handle]
            if op == 15:
                return content[offset:offset+length]
            if op == 16:
                view.name_thread(path, caller, body[40:40+length])
                return pack("=II", length, 0)
            out = bytearray()
            for i, name in enumerate(content[offset:], offset + 1):
                child = path + (name,)
                try:
                    mode = view.inspect(child, caller)
                except OSError:
                    continue
                encoded = name.encode()
                record = pack("=QQII", inode(child), i, len(encoded), mode >> 12) + encoded
                record += bytes(-len(record) % 8)
                if len(out) + len(record) > length:
                    break
                out.extend(record)
            return bytes(out)
        if op in (18, 29):  # RELEASE, RELEASEDIR
            handles.pop(unpack("=Q", body)[0], None)
            return b""
        if op in (20, 25, 30, 34):
            return b""
        raise OSError(errno.ENOSYS, "unsupported")

    while True:
        try:
            request = os.read(fd, 131072)
        except OSError as exc:
            if exc.errno == errno.ENODEV:
                break
            raise
        _, op, token, node, _, _, caller, _ = unpack("=IIQQIIII", request)
        if op in (2, 42):  # FORGET
            continue
        if op == 38:
            return
        error, data = 0, b""
        try:
            if op == 26:  # INIT
                data = pack("=IIIIHHII", 7, 26, 0, 0, 4, 3, 65536, 1) + bytes(36)
            else:
                data = answer(op, node, caller, request[40:])
        except (ValueError, KeyError, TypeError):
            error = -errno.ENOENT
        except OSError as exc:
            error = -(exc.errno or errno.EIO)
        try:
            os.write(fd, pack("=IiQ", len(data)+16, error, token) + data)
        except OSError as exc:
            if exc.errno != errno.ENOENT:  # interrupted request
                raise


def attach(descriptors, mount, restrict):
    fuse, server, hardware = descriptors
    mount("worker", "/proc", "fuse", 2 | 4 | 8,
          f"fd={fuse},rootmode=40000,user_id=0,group_id=0,default_permissions")
    if os.fork() == 0:
        try:
            os.chdir("/")
            # Only the three descriptors below and stderr survive. No network
            # listener, worker requests, SSH pipe, or host directory for data.
            retain = sorted([2, *descriptors])
            lower = 0
            for number in retain:
                os.closerange(lower, number)
                lower = number + 1
            os.closerange(lower, 1048576)
            restrict()
            serve(fuse, View(server, hardware))
            os._exit(0)
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            os._exit(1)
    for fd in descriptors:
        os.close(fd)
    if not os.path.isfile("/proc/meminfo"):
        raise RuntimeError("private process view did not initialize")
