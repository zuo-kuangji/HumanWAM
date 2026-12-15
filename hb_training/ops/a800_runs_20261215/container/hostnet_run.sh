#!/bin/bash
# A800 pilot: each rollout in its own user + network namespace (private loopback for SONIC's DDS), as bwrap --unshare-net
exec unshare -Urn -- "$(dirname "$1")/python" -c 'import fcntl, os, socket, struct, sys
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); req = struct.pack("16sH14s", b"lo", 0, b"")
flags = struct.unpack("16sH14s", fcntl.ioctl(s.fileno(), 0x8913, req))[1]
fcntl.ioctl(s.fileno(), 0x8914, struct.pack("16sH14s", b"lo", flags | 1, b""))
os.execv(sys.argv[1], sys.argv[1:])' "$@"
