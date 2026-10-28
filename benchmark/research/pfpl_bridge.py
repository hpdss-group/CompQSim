"""Pipe client for the guarded, unmodified production PFPLraw AoS adapter."""
import os
import struct
import subprocess

import numpy as np


class Bridge:
    def __init__(self, executable, block=65536, physical_gpu=2, stderr=None):
        env = os.environ.copy()
        env.update(ROCR_VISIBLE_DEVICES=str(physical_gpu), HIP_VISIBLE_DEVICES="0",
                   OMP_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
        env["LD_LIBRARY_PATH"] = ":".join([
            "/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/lib",
            "/opt/dtk-26.04/.hyhal/hydm/lib", "/opt/mpi/lib",
            "/workspace/CompQSim/third-party/hipSZ/install/lib",
            env.get("LD_LIBRARY_PATH", "")])
        self.block = block
        self.process = subprocess.Popen([str(executable), str(block)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=stderr, env=env)

    def _read(self, size):
        parts = []
        remaining = size
        while remaining:
            part = self.process.stdout.read(remaining)
            if not part:
                raise RuntimeError("PFPL bridge closed before complete reply")
            parts.append(part)
            remaining -= len(part)
        return b"".join(parts)

    def roundtrip(self, state, epsilon):
        x = np.ascontiguousarray(state, dtype=np.complex64)
        if x.ndim != 1 or not x.size or x.size % self.block:
            raise ValueError("state must contain whole research blocks")
        self.process.stdin.write(struct.pack("<Qd", x.size, float(epsilon)))
        self.process.stdin.write(x.tobytes())
        self.process.stdin.flush()
        values = struct.unpack("<QQQQdd", self._read(48))
        q = np.frombuffer(self._read(x.nbytes), dtype=np.complex64).copy()
        return q, dict(zip(["serialized_bytes", "raw_blocks", "zero_blocks",
                            "native_blocks", "encode_decode_ms", "transfer_ms"], values))

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write(struct.pack("<Q", 0))
            self.process.stdin.flush()
            self.process.stdin.close()
        rc = self.process.wait(timeout=30)
        self.process.stdout.close()
        if rc:
            raise RuntimeError(f"PFPL bridge exited {rc}")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)
        else:
            self.close()
