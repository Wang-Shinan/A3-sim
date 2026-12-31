"""Exec-isolated MuJoCo environment process for fleet collectors.

The render/CUDA interaction on this host can stall a collector whose MuJoCo
rendering shares the process with the CUDA-native policy. This module moves
ONLY the environment (including EGL camera rendering) into an exec-isolated
subprocess; the CUDA native model, residual sampler and CFM collection stay in
the collector process, and the learner stays in its own process. Only CPU
numpy observations, info dicts and action arrays cross the IPC boundary; no
live simulator objects, GL contexts or CUDA tensors are transported. The
child never constructs a native model or learner and must not initialize
torch.cuda (evidence is asserted, not assumed).

This is a mitigation under validation; it does not claim the underlying
driver fault is fixed.
"""
from __future__ import annotations

import ctypes
import importlib
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DEFAULT_FACTORY = "a3_dual_arm_sim.workflows.benchmark:make_cookie_benchmark"


def _extras(env):
    """Pickle-safe per-call environment state mirrored onto the proxy."""
    joint = getattr(env, "current_joint_action", None)
    data = getattr(env, "data", None)
    return dict(
        current_joint_action=(None if joint is None else np.asarray(joint).copy()),
        randomization_metadata=getattr(env, "randomization_metadata", None),
        data_time=(0.0 if data is None else float(getattr(data, "time", 0.0))),
    )


def _worker_render_evidence(env, identity):
    """Prove the child's live GL context renders on the leased physical GPU."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        raise RuntimeError("Render worker must never initialize CUDA")
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p

    def proc(name, *args):
        address = egl.eglGetProcAddress(name)
        if not address:
            raise RuntimeError(f"Missing EGL function {name!r}")
        return ctypes.CFUNCTYPE(ctypes.c_uint, *args)(address)

    egl.eglGetCurrentDisplay.restype = ctypes.c_void_p
    display = egl.eglGetCurrentDisplay()
    query_display = proc(b"eglQueryDisplayAttribEXT", ctypes.c_void_p, ctypes.c_int,
                         ctypes.POINTER(ctypes.c_ssize_t))
    device = ctypes.c_ssize_t()
    if not query_display(display, 0x322C, ctypes.byref(device)):  # EGL_DEVICE_EXT
        raise RuntimeError("Cannot identify current EGL display device")
    query_device = proc(b"eglQueryDeviceAttribEXT", ctypes.c_void_p, ctypes.c_int,
                        ctypes.POINTER(ctypes.c_ssize_t))
    ordinal = ctypes.c_ssize_t(-1)
    # EGL_CUDA_DEVICE_NV: the EGL device's CUDA ordinal inside this process.
    if not query_device(ctypes.c_void_p(device.value), 0x323A, ctypes.byref(ordinal)):
        raise RuntimeError("Current EGL device has no CUDA ordinal")
    if ordinal.value != 0:
        raise RuntimeError(f"Live render device is CUDA ordinal {ordinal.value}, expected 0")
    cuda = ctypes.CDLL("libcuda.so.1")

    def checked(rc):
        if rc != 0:
            raise RuntimeError(f"CUDA driver query failed: {rc}")

    checked(cuda.cuInit(0))
    handle = ctypes.c_int()
    checked(cuda.cuDeviceGet(ctypes.byref(handle), 0))
    pci = ctypes.create_string_buffer(64)
    checked(cuda.cuDeviceGetPCIBusId(pci, len(pci), handle))
    device_uuid = (ctypes.c_ubyte * 16)()
    checked(cuda.cuDeviceGetUuid(ctypes.byref(device_uuid), handle))
    import uuid as _uuid
    cuda_uuid = "GPU-" + str(_uuid.UUID(bytes=bytes(device_uuid)))
    lease = os.environ.get("A3_EVAL_GPU_LEASE_UUID") or os.environ.get("A3_EVAL_GPU")
    if lease and cuda_uuid.lower() != lease.lower():
        raise RuntimeError(f"Live render GPU {cuda_uuid} differs from leased GPU {lease}")
    metadata_path = os.environ.get("A3_EVAL_RENDERING_METADATA")
    if metadata_path:
        binding = json.loads(Path(metadata_path).read_text())
        for key in ("cuda_uuid", "render_pci_bus_id"):
            expected = binding.get(key)
            actual = cuda_uuid if key == "cuda_uuid" else pci.value.decode()
            if expected is not None and str(expected).lower() != actual.lower():
                raise RuntimeError(f"Live render {key} {actual} differs from binding {expected}")
    evidence = dict(identity)
    evidence.update(
        renderer_process_pid=os.getpid(),
        renderer_cuda_initialized=False,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        mujoco_egl_device_id=os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        egl_cuda_device_ordinal=ordinal.value,
        render_pci_bus_id=pci.value.decode(),
        cuda_uuid=cuda_uuid,
        lease_uuid=lease,
        rendering_metadata_path=metadata_path,
    )
    return evidence


def _worker(connection, payload):
    """Child main: build the real environment, then serve CPU RPCs.

    Startup and the serve loop share one protected error path so failures
    always surface their traceback to the parent and clean up the env.
    """
    env = None
    try:
        factory = payload["factory"]
        module, name = factory.rsplit(":", 1)
        benchmark = getattr(importlib.import_module(module), name)(**payload["kwargs"])
        env = benchmark.create_env(render_cameras=True)
        torch = sys.modules.get("torch")
        cuda_initialized = bool(torch is not None and torch.cuda.is_initialized())
        if cuda_initialized:
            raise RuntimeError("Render worker must never initialize CUDA")
        connection.send(("ok", dict(
            pid=os.getpid(),
            cuda_initialized=cuda_initialized,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            mujoco_egl_device_id=os.environ.get("MUJOCO_EGL_DEVICE_ID"),
            action_mode=getattr(env, "action_mode", None))))
        while True:
            try:
                operation, data = connection.recv()
            except EOFError:
                break
            if operation == "reset":
                seed, options = data
                observation, info = env.reset(seed=seed, options=options)
                result = (observation, info, _extras(env))
            elif operation == "step":
                result = (tuple(env.step(np.asarray(data))), _extras(env))
            elif operation == "verify_renderer":
                from roboloop_rl.runtime.native import verify_renderer
                result = _worker_render_evidence(env, verify_renderer(env))
            elif operation == "close":
                connection.send(("ok", None))
                break
            else:
                raise ValueError(f"Unknown environment operation: {operation}")
            connection.send(("ok", result))
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        try:
            if env is not None and hasattr(env, "close"):
                env.close()
        finally:
            connection.close()


def _worker_main():
    if len(sys.argv) != 3 or sys.argv[1] != "--worker-fd":
        raise SystemExit("Launched internally by ProcessEnv only")
    connection = Connection(int(sys.argv[2]))
    payload = connection.recv()
    # Orphaned renderers must not outlive a killed collector.
    parent_pid = int(payload["parent_pid"])
    if os.name == "posix":
        PR_SET_PDEATHSIG = 1
        if ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            connection.close()
            os._exit(1)
    if os.getppid() != parent_pid:
        connection.close()
        os._exit(1)
    _worker(connection, payload)


class ProcessEnv:
    """CPU RPC proxy for a MuJoCo environment living in its own process."""

    def __init__(self, benchmark_kwargs, *, timeout_seconds, log_path=None, _factory=None):
        if os.name != "posix":
            raise RuntimeError("ProcessEnv requires POSIX file descriptor passing")
        self._timeout = float(timeout_seconds)
        self._closed = False
        self._failed = False
        self._connection, child = multiprocessing.Pipe()
        child_env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self._log_stream = open(log_path, "ab")
        else:
            self._log_stream = subprocess.DEVNULL
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-m", __name__, "--worker-fd", str(child.fileno())],
                env=child_env, pass_fds=(child.fileno(),),
                stdout=self._log_stream, stderr=subprocess.STDOUT)
        except BaseException:
            child.close()
            self._connection.close()
            if hasattr(self._log_stream, "close"):
                self._log_stream.close()
            raise
        finally:
            child.close()
        try:
            self._connection.send(dict(factory=_factory or DEFAULT_FACTORY,
                                       kwargs=benchmark_kwargs,
                                       parent_pid=os.getpid()))
            # Startup imports the environment stack, so the handshake gets a
            # bounded floor independent of the per-RPC timeout.
            ready = self._receive(timeout=max(self._timeout, 60.0))
        except BaseException:
            self._failed = True
            self.close()
            raise
        if ready.get("cuda_initialized"):
            self._failed = True
            self.close()
            raise RuntimeError("Environment worker reported an initialized CUDA context")
        self.worker_info = ready
        self.action_mode = ready.get("action_mode")
        self.current_joint_action = None
        self.randomization_metadata = None
        self.data = SimpleNamespace(time=0.0)

    @property
    def pid(self):
        return self._process.pid

    def _store_extras(self, extras):
        self.current_joint_action = extras["current_joint_action"]
        self.randomization_metadata = extras["randomization_metadata"]
        self.data.time = extras["data_time"]

    def _terminate(self):
        if self._process.poll() is not None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    def _receive(self, timeout=None):
        if not self._connection.poll(self._timeout if timeout is None else timeout):
            self._failed = True
            self._terminate()
            raise TimeoutError(f"Environment process {self._process.pid} did not respond")
        try:
            status, payload = self._connection.recv()
        except (EOFError, OSError) as error:
            self._failed = True
            raise RuntimeError(f"Environment process {self._process.pid} disconnected") from error
        if status != "ok":
            self._failed = True
            raise RuntimeError(f"Environment worker failed:\n{payload}")
        return payload

    def _request(self, operation, payload=None):
        if self._closed:
            raise RuntimeError("Environment process is closed")
        try:
            self._connection.send((operation, payload))
        except (EOFError, BrokenPipeError, OSError) as error:
            self._failed = True
            raise RuntimeError("Environment process disconnected") from error
        return self._receive()

    def reset(self, *, seed, options):
        observation, info, extras = self._request("reset", (seed, options))
        self._store_extras(extras)
        return observation, info

    def step(self, action):
        # Coerce to an owned CPU numpy array so no live accelerator object is
        # implicitly pickled into the render worker.
        result, extras = self._request("step", np.asarray(action).copy())
        self._store_extras(extras)
        return result

    def verify_renderer(self):
        return self._request("verify_renderer")

    def close(self):
        if self._closed:
            return
        try:
            if not self._failed:
                try:
                    self._request("close")
                except (RuntimeError, TimeoutError):
                    pass
        finally:
            self._closed = True
            self._connection.close()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._terminate()
            if hasattr(self._log_stream, "close"):
                self._log_stream.close()


if __name__ == "__main__":
    _worker_main()
