"""Executor that runs ``geofuse.jobs.runners`` callables in child processes.

Every engine submits through :meth:`submit_subprocess_job` — GVI, NDVI and
fusion each have a thin wrapper (``submit_gvi_subprocess`` and friends) that
names the child entry point. The executor owns a single process-level GPU lock
and drives the surrounding ``JobStore.transition(...)`` calls, so runners only
call ``ctx.progress(...)``, ``ctx.heartbeat()``, ``ctx.is_cancelled()``.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from geofuse.logger import bind_job_log_buffer, unbind_job_log_buffer
from geofuse.persistence.job_store import JobRecord, JobStore

logger = logging.getLogger(__name__)


def _trim_ndvi_dataset_for_subprocess(dataset_data: dict) -> dict:
    """Keep only the engine-input keys; drop UI-only state for pickling.

    Session-state dataset dicts can accumulate ``results`` and ``meta`` from
    earlier runs / restored scans. The NDVI runner only needs ``raw`` (the
    study-area GeoDataFrame). Shipping the rest across the spawn boundary
    is wasteful and would orphan any writes the runner did to the dict
    (the child's mutations aren't visible to the parent).
    """
    out: dict = {}
    if "raw" in dataset_data:
        out["raw"] = dataset_data["raw"]
    if "type" in dataset_data:
        out["type"] = dataset_data["type"]
    return out


class JobExecutor:
    """Runs each job in a child process, watched from a thread pool.

    The pool holds one watcher thread per running job — it drains the child's
    message queue and drives the store transitions; the engine work itself
    happens in the child. A shared GPU lock serialises the jobs that need it.
    """

    def __init__(self, store: JobStore, max_workers: int = 4):
        self._store = store
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="geofuse-job"
        )
        self._gpu_lock = threading.Lock()
        self._lock = threading.Lock()
        self._futures: dict[str, Future] = {}

    @property
    def gpu_lock(self) -> threading.Lock:
        """Module-level GPU serialization. Workers must acquire before GPU work."""
        return self._gpu_lock

    @property
    def store(self) -> JobStore:
        return self._store

    @staticmethod
    def _stop_process(proc, *, grace_s: float) -> None:
        """See the child out, escalating until it is actually gone.

        ``terminate`` is the polite signal and ``kill`` the one that cannot be
        ignored; on Windows the two differ only in that the second is retried,
        which is what a child wedged inside a native call needs. The child's own
        pool workers are not signalled here and do not need to be: each was
        started through :func:`geofuse.parallel.worker_setup`, so it is waiting
        on this process's sentinel and exits as soon as it goes.

        Safe on a process that never started — a spawn that raised leaves a
        handle that cannot be joined at all.
        """
        if not proc.is_alive() and proc.exitcode is None:
            return
        proc.join(timeout=grace_s)
        if not proc.is_alive():
            return
        proc.terminate()
        proc.join(timeout=5)
        if not proc.is_alive():
            return
        try:
            proc.kill()
        except Exception:  # noqa: BLE001 — already exited, or no such signal
            pass
        proc.join(timeout=5)

    def submit_subprocess_job(
        self,
        record: JobRecord,
        child_fn: Callable[..., None],
        child_kwargs: dict,
        *,
        process_name: str | None = None,
    ) -> Future:
        """Run any engine job in a fresh ``multiprocessing.spawn`` child.

        Engine-agnostic watcher: GVI, NDVI, and (eventually) Fusion all share
        this same scaffold — only the ``child_fn`` and its keyword arguments
        differ. The watcher task in the thread pool:

          1. Spawns the child via ``multiprocessing.get_context("spawn")``.
          2. Bridges the parent's ``threading.Event`` cancel into the child's
             ``multiprocessing.Event`` so ``JobStore.request_cancel(...)``
             works unchanged.
          3. Drains the event queue (via
             :func:`geofuse.jobs.subprocess_runner.drain_events_until_done`),
             applying progress / log / heartbeat events to the JobStore until
             COMPLETE / ERROR / cancelled.
          4. Joins the child and transitions the record to its terminal status.

        Callers pass ``child_kwargs`` containing every picklable argument the
        child needs; the watcher injects ``event_queue`` and ``cancel_event``
        on top. Any unpicklable parent state (e.g. ``PanoCache``) must be
        stripped before calling — pass a path or DB filename instead and let
        the child reopen its own handle.
        """
        import multiprocessing as mp

        from geofuse.jobs.subprocess_runner import drain_events_until_done

        # Use spawn explicitly so behaviour is identical across OSes and so
        # the child doesn't inherit the parent's CUDA / Streamlit state.
        mp_ctx = mp.get_context("spawn")
        event_queue = mp_ctx.Queue()
        cancel_event = mp_ctx.Event()
        pause_event = mp_ctx.Event()

        proc_kwargs = dict(child_kwargs)
        proc_kwargs["event_queue"] = event_queue
        proc_kwargs["cancel_event"] = cancel_event
        proc_kwargs["pause_event"] = pause_event

        proc = mp_ctx.Process(
            target=child_fn,
            kwargs=proc_kwargs,
            name=process_name or f"{record.type}-child-{record.id}",
            daemon=False,
        )

        parent_cancel = record.cancel_event
        parent_pause = record.pause_event

        def _watcher() -> None:
            bind_job_log_buffer(record.id)
            self._store.transition(record.id, "running")

            # Bridge parent threading.Event ↔ child mp.Event.
            bridge_stop = threading.Event()

            def _cancel_bridge() -> None:
                while not bridge_stop.is_set():
                    # Pause can toggle both ways, so mirror it continuously
                    # rather than latching like cancel.
                    if parent_pause.is_set():
                        pause_event.set()
                    else:
                        pause_event.clear()
                    if parent_cancel.is_set():
                        cancel_event.set()
                        return
                    if not proc.is_alive():
                        return
                    time.sleep(0.25)

            bridge_thread = threading.Thread(
                target=_cancel_bridge, daemon=True, name=f"cancel-bridge-{record.id}"
            )

            try:
                try:
                    # A fusion job runs its BLAS on a few threads: the engine
                    # gains little past four, and each thread's buffers count
                    # against the commit limit. Other jobs size their own.
                    from geofuse import parallel

                    fusion = record.type == "fusion"
                    threads = parallel.job_threads() if fusion else None
                    with parallel.job_thread_env(threads):
                        proc.start()
                except Exception as exc:  # noqa: BLE001
                    self._store.transition(
                        record.id,
                        "error",
                        error=f"Failed to spawn {record.type} subprocess: "
                        f"{type(exc).__name__}: {exc}",
                    )
                    rec = self._store.get(record.id)
                    if rec is not None:
                        rec.extra["error_detail"] = traceback.format_exc()
                    return

                bridge_thread.start()

                status, payload = drain_events_until_done(
                    record.id,
                    self._store,
                    event_queue,
                    cancel_event,
                    process_handle=proc,
                )

                bridge_stop.set()
                # A child that already sent its terminal message only has to
                # unwind; one we stopped waiting for may still be inside the
                # phase that ignored the cancel, so it goes straight to the
                # escalation.
                self._stop_process(proc, grace_s=2.0 if status == "cancelled" else 30.0)

                if status == "completed":
                    # The child returns ``output_paths=[]`` when it short-
                    # circuits on cancel, which would otherwise look like a
                    # successful empty completion. Treat any COMPLETE that
                    # arrives after cancel was requested as a real cancel.
                    if cancel_event.is_set() or parent_cancel.is_set():
                        self._store.transition(record.id, "cancelled")
                    else:
                        self._store.transition(
                            record.id, "completed", output_paths=payload
                        )
                elif status == "error":
                    short_msg, tb = payload
                    self._store.transition(record.id, "error", error=short_msg)
                    rec = self._store.get(record.id)
                    if rec is not None:
                        rec.extra["error_detail"] = tb
                elif status == "cancelled":
                    self._store.transition(record.id, "cancelled")
            finally:
                bridge_stop.set()
                # Covers the paths that never reached the join above — a
                # transition that raised, or the watcher thread itself failing.
                if proc.is_alive():
                    self._stop_process(proc, grace_s=0.0)
                try:
                    event_queue.close()
                except Exception:
                    pass
                unbind_job_log_buffer()
                with self._lock:
                    self._futures.pop(record.id, None)

        future = self._pool.submit(_watcher)
        with self._lock:
            self._futures[record.id] = future
        return future

    # ────────────────────────────────────────────────────────────
    # Engine wrappers around ``submit_subprocess_job``
    # ────────────────────────────────────────────────────────────

    def _submit(
        self,
        record: JobRecord,
        job_type: str,
        run_kwargs: dict,
        process_name: str,
        pano_cache_db_path: str | None = None,
    ) -> Future:
        """Run ``job_type``'s runner with ``run_kwargs`` in a fresh child
        (:func:`geofuse.jobs.subprocess_runner.run_child`)."""
        from geofuse.jobs.subprocess_runner import run_child

        child_kwargs = {"job_id": record.id, "job_type": job_type}
        child_kwargs["run_kwargs"] = run_kwargs
        if pano_cache_db_path is not None:
            child_kwargs["pano_cache_db_path"] = pano_cache_db_path
        return self.submit_subprocess_job(
            record,
            run_child,
            child_kwargs,
            process_name=f"{process_name}-{record.id}",
        )

    def submit_gvi_subprocess(
        self, record: JobRecord, *, pano_cache_db_path: str, **run_kwargs
    ) -> Future:
        """Run a GVI job (:func:`geofuse.jobs.runners.run_gvi`) in a fresh
        subprocess. The parent-only ``PanoCache`` is stripped before
        pickling; the child reopens its own from ``pano_cache_db_path``."""
        run_kwargs["dataset_data"] = _without_cache(run_kwargs["dataset_data"])
        return self._submit(record, "gvi", run_kwargs, "gvi-child", pano_cache_db_path)

    def submit_gvi_column_subprocess(
        self, record: JobRecord, *, pano_cache_db_path: str, **run_kwargs
    ) -> Future:
        """Run a per-year GVI (date-column) job
        (:func:`geofuse.jobs.runners.run_gvi_column`) in a fresh subprocess."""
        run_kwargs["dataset_data"] = _without_cache(run_kwargs["dataset_data"])
        return self._submit(
            record, "gvi_column", run_kwargs, "gvi-col-child", pano_cache_db_path
        )

    def submit_gvi_merge_subprocess(self, record: JobRecord, **run_kwargs) -> Future:
        """Merge a sharded GVI run in a fresh subprocess (see
        :func:`geofuse.jobs.gvi_shards.run_gvi_merge` for the arguments)."""
        run_kwargs["dataset_data"] = _without_cache(run_kwargs.pop("dataset_data"))
        return self._submit(record, "gvi_merge", run_kwargs, "gvi-merge-child")

    def submit_fusion_subprocess(
        self,
        record: JobRecord,
        run_kwargs: dict,
    ) -> Future:
        """Run a fusion job in a fresh subprocess. See :meth:`submit_subprocess_job`.

        Isolates the GIL-bound discovery search + reporting from the
        Streamlit render loop. All of ``run_fusion``'s arguments are
        JSON-persisted run config, so ``run_kwargs`` pickles cleanly across the
        spawn boundary. Stage-ledger updates ride the wire protocol's
        ``MSG_STAGE_LEDGER`` message; ``cancel_check`` works unchanged via the
        bridged ``mp.Event``.
        """
        return self._submit(record, "fusion", run_kwargs, "fusion-child")

    def submit_ndvi_subprocess(self, record: JobRecord, **run_kwargs) -> Future:
        """Run an NDVI (single-range) job (:func:`geofuse.jobs.runners.run_ndvi`)
        in a fresh subprocess, which isolates Earth Engine HTTP, zip decoding
        and reprojection from the Streamlit GIL."""
        return self._submit(record, "ndvi", _ndvi_args(run_kwargs), "ndvi-child")

    def submit_ndvi_column_subprocess(self, record: JobRecord, **run_kwargs) -> Future:
        """Run a per-year NDVI (date-column) job
        (:func:`geofuse.jobs.runners.run_ndvi_column`) in a fresh subprocess."""
        return self._submit(
            record, "ndvi_column", _ndvi_args(run_kwargs), "ndvi-col-child"
        )

    def submit_cgi_map_subprocess(self, record: JobRecord, **run_kwargs) -> Future:
        """Make CGI maps (:func:`geofuse.jobs.cgi_map.run_cgi_map`) in a fresh
        subprocess."""
        return self._submit(record, "cgi_map", run_kwargs, "cgi-map-child")

    def shutdown(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)


def _without_cache(dataset_data: dict) -> dict:
    """``dataset_data`` without the parent's ``PanoCache`` handle."""
    return {k: v for k, v in dataset_data.items() if k != "cache_ref"}


def _ndvi_args(run_kwargs: dict) -> dict:
    """An NDVI runner's arguments as they cross the spawn boundary: the
    dataset trimmed to the engine inputs, plain picklable option values."""
    out = dict(run_kwargs)
    out["dataset_data"] = _trim_ndvi_dataset_for_subprocess(out["dataset_data"])
    for key, cast in (
        ("temporal_reducers", tuple),
        ("water_mask", bool),
        ("cloud_handling", str),
        ("reflectance", str),
        ("substitute_2012", bool),
    ):
        if key in out:
            out[key] = cast(out[key])
    if "chains" in out:
        out["chains"] = [dict(c) for c in out["chains"]] if out["chains"] else None
    return out
