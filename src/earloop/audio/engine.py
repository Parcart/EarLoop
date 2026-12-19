from __future__ import annotations

import queue
import threading
import time
from typing import Any, Iterator, Optional

import numpy as np
import sounddevice as sd

from .processors import AudioProcessor, PassthroughProcessor

class AudioEngine:
    """
    Real-time bridge:
      capture device -> processor -> playback device

    Callback stays internal. The rest of the project sees a normal OO API.
    """

    def __init__(
        self,
        capture_device: int,
        playback_device: int,
        samplerate: int,
        channels: int = 2,
        blocksize: int = 1024,
        dtype: str = "float32",
        latency: str = "low",
        queue_blocks: int = 16,
        processor: Optional[AudioProcessor] = None,
        capture_extra_settings: Any | None = None,
    ):
        self.capture_device = capture_device
        self.playback_device = playback_device
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self.dtype = dtype
        self.latency = latency
        self.capture_extra_settings = capture_extra_settings

        self.processor: AudioProcessor = processor or PassthroughProcessor()
        self._processor_lock = threading.Lock()
        self._pending_processor: Optional[AudioProcessor] = None
        self._active_processor_signature = getattr(self.processor, "_earloop_processor_signature", None)
        self._active_processor_reason = getattr(self.processor, "_earloop_apply_reason", "engine_init")
        self._pending_processor_signature: str | None = None
        self._pending_processor_reason: str | None = None
        self._pending_processor_revision: int | None = None
        self._pending_processor_queued_at_ns: int | None = None
        self._processor_request_revision = 0
        self._processor_revision = 0
        self._processor_swap_count = 0
        self._processor_skip_count = 0
        self._last_processor_swap: dict[str, Any] | None = None
        self._last_first_processed: dict[str, Any] | None = None
        self._first_processed_pending = False
        self._block_index = 0
        self._processing_duration_ms = 0.0
        self._loop_iteration_duration_ms = 0.0

        self._capture_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_blocks)
        self._playback_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_blocks)
        self._monitor_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_blocks * 4)

        self._streams_lock = threading.RLock()
        self._worker_stop = threading.Event()
        self._running = False
        self._worker: Optional[threading.Thread] = None
        self._input_stream = None
        self._output_stream = None

        self.xruns = {"input": 0, "output": 0, "worker": 0}

    def set_processor(
        self,
        processor: AudioProcessor,
        *,
        reason: str = "unspecified",
        signature: str | None = None,
    ) -> bool:
        """Stage a processor for the next block without touching live streams."""
        processor_signature = signature or getattr(processor, "_earloop_processor_signature", None)
        with self._processor_lock:
            current_signature = self._pending_processor_signature or self._active_processor_signature
            if processor_signature is not None and processor_signature == current_signature:
                self._processor_skip_count += 1
                return False
            self._processor_request_revision += 1
            revision = self._processor_request_revision
            queued_at_ns = time.time_ns()
            if self._running:
                self._pending_processor = processor
                self._pending_processor_signature = processor_signature
                self._pending_processor_reason = reason
                self._pending_processor_revision = revision
                self._pending_processor_queued_at_ns = queued_at_ns
                return True
            self._commit_processor_locked(processor, processor_signature, reason, revision, queued_at_ns)
            return True

    def _commit_processor_locked(
        self,
        processor: AudioProcessor,
        signature: str | None,
        reason: str,
        revision: int,
        queued_at_ns: int,
    ) -> None:
        old_identity = id(self.processor)
        committed_at_ns = time.time_ns()
        self.processor = processor
        self._active_processor_signature = signature
        self._active_processor_reason = reason
        self._pending_processor = None
        self._pending_processor_signature = None
        self._pending_processor_reason = None
        self._pending_processor_revision = None
        self._pending_processor_queued_at_ns = None
        self._processor_revision = revision
        self._processor_swap_count += 1
        self._first_processed_pending = True
        self._last_processor_swap = {
            "queuedAtNs": queued_at_ns,
            "committedAtNs": committed_at_ns,
            "swapLatencyMs": (committed_at_ns - queued_at_ns) / 1_000_000.0,
            "reason": reason,
            "target": getattr(processor, "_earloop_target", None),
            "revision": revision,
            "oldProcessorIdentity": old_identity,
            "newProcessorIdentity": id(processor),
            "signature": signature,
        }

    def _processor_for_next_block(self) -> AudioProcessor:
        with self._processor_lock:
            if self._pending_processor is not None:
                self._commit_processor_locked(
                    self._pending_processor,
                    self._pending_processor_signature,
                    self._pending_processor_reason or "unspecified",
                    self._pending_processor_revision or (self._processor_revision + 1),
                    self._pending_processor_queued_at_ns or time.time_ns(),
                )
            return self.processor

    def _record_first_processed_block(
        self,
        processor: AudioProcessor,
        input_block: np.ndarray,
        output_block: np.ndarray,
        processing_duration_ms: float,
    ) -> None:
        if not self._first_processed_pending:
            return
        input_rms = float(np.sqrt(np.mean(np.square(np.asarray(input_block, dtype=np.float64)))))
        output_rms = float(np.sqrt(np.mean(np.square(np.asarray(output_block, dtype=np.float64)))))
        processed_at_ns = time.time_ns()
        with self._processor_lock:
            if not self._first_processed_pending or processor is not self.processor:
                return
            committed_at_ns = int((self._last_processor_swap or {}).get("committedAtNs", processed_at_ns))
            self._last_first_processed = {
                "processedAtNs": processed_at_ns,
                "timeFromCommitMs": (processed_at_ns - committed_at_ns) / 1_000_000.0,
                "revision": self._processor_revision,
                "processorIdentity": id(processor),
                "signature": self._active_processor_signature,
                "reason": self._active_processor_reason,
                "target": getattr(processor, "_earloop_target", None),
                "blockIndex": self._block_index,
                "processingDurationMs": processing_duration_ms,
                "inputRms": input_rms,
                "outputRms": output_rms,
            }
            self._first_processed_pending = False

    def get_debug_snapshot(self) -> dict[str, Any]:
        with self._streams_lock:
            input_stream = self._input_stream
            output_stream = self._output_stream
            with self._processor_lock:
                processor = self.processor
                processor_diagnostics = {
                    "processorIdentity": id(processor),
                    "processorSignature": self._active_processor_signature,
                    "processorCoefficientsHash": getattr(processor, "_earloop_coefficients_hash", None),
                    "processorApplyReason": self._active_processor_reason,
                    "processorRevision": self._processor_revision,
                    "processorSwapCount": self._processor_swap_count,
                    "processorSkipCount": self._processor_skip_count,
                    "pendingProcessorIdentity": id(self._pending_processor) if self._pending_processor is not None else None,
                    "pendingProcessorSignature": self._pending_processor_signature,
                    "pendingProcessorCoefficientsHash": getattr(self._pending_processor, "_earloop_coefficients_hash", None),
                    "pendingProcessorReason": self._pending_processor_reason,
                    "pendingProcessorRevision": self._pending_processor_revision,
                    "pendingProcessorQueuedAtNs": self._pending_processor_queued_at_ns,
                    "lastProcessorSwap": dict(self._last_processor_swap) if self._last_processor_swap is not None else None,
                    "lastFirstProcessed": dict(self._last_first_processed) if self._last_first_processed is not None else None,
                }
            return {
                "running": self._running,
                "captureDevice": self.capture_device,
                "playbackDevice": self.playback_device,
                "samplerate": self.samplerate,
                "channels": self.channels,
                "blocksize": self.blocksize,
                "blockIndex": self._block_index,
                "blockDurationMs": self.blocksize * 1000.0 / self.samplerate,
                "processingDurationMs": self._processing_duration_ms,
                "loopIterationDurationMs": self._loop_iteration_duration_ms,
                "captureBacklogFrames": self._capture_queue.qsize() * self.blocksize,
                "captureBacklogMs": self._capture_queue.qsize() * self.blocksize * 1000.0 / self.samplerate,
                "playbackBacklogFrames": self._playback_queue.qsize() * self.blocksize,
                "playbackBacklogMs": self._playback_queue.qsize() * self.blocksize * 1000.0 / self.samplerate,
                "dtype": self.dtype,
                "latency": self.latency,
                "processorClass": processor.__class__.__name__ if processor is not None else None,
                **processor_diagnostics,
                "inputStreamActive": bool(getattr(input_stream, "active", False)) if input_stream is not None else False,
                "outputStreamActive": bool(getattr(output_stream, "active", False)) if output_stream is not None else False,
                "inputQueueSize": self._capture_queue.qsize(),
                "playbackQueueSize": self._playback_queue.qsize(),
                "monitorQueueSize": self._monitor_queue.qsize(),
                "xruns": dict(self.xruns),
            }

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Install it before starting AudioEngine.")
        with self._streams_lock:
            if self._running:
                return
            self._worker_stop.clear()
            self._worker = threading.Thread(target=self._worker_loop, name="audio-worker", daemon=True)
            self._worker.start()

            self._input_stream = sd.InputStream(
                device=self.capture_device,
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                channels=self.channels,
                dtype=self.dtype,
                latency=self.latency,
                extra_settings=self.capture_extra_settings,
                callback=self._input_callback,
            )
            self._output_stream = sd.OutputStream(
                device=self.playback_device,
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                channels=self.channels,
                dtype=self.dtype,
                latency=self.latency,
                callback=self._output_callback,
            )
            self._input_stream.start()
            self._output_stream.start()
            self._running = True

    def stop(self) -> None:
        with self._streams_lock:
            if not self._running:
                return
            self._worker_stop.set()

            for stream in (self._input_stream, self._output_stream):
                if stream is not None:
                    try:
                        stream.stop()
                    finally:
                        stream.close()

            self._input_stream = None
            self._output_stream = None
            self._running = False

        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None

        self._drain_queue(self._capture_queue)
        self._drain_queue(self._playback_queue)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "AudioEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    @staticmethod
    def list_devices() -> list[dict]:
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")
        return list(sd.query_devices())

    @staticmethod
    def print_devices() -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
        for i, dev in enumerate(devices):
            hostapi_name = hostapis[dev["hostapi"]]["name"]
            print(
                f"{i:>3} | {dev['name']} | hostapi={hostapi_name} | "
                f"in={dev['max_input_channels']} | out={dev['max_output_channels']} | "
                f"default_sr={int(dev['default_samplerate'])}"
            )

    def iter_monitor(self) -> Iterator[np.ndarray]:
        """Optional generator for GUI meters or debug consumers."""
        while self._running or not self._monitor_queue.empty():
            try:
                yield self._monitor_queue.get(timeout=0.2)
            except queue.Empty:
                if not self._running:
                    break

    def _input_callback(self, indata, frames, time, status) -> None:
        if status:
            self.xruns["input"] += 1
        chunk = np.array(indata, copy=True)
        self._put_drop_oldest(self._capture_queue, chunk, xrun_key="input")

    def _output_callback(self, outdata, frames, time, status) -> None:
        if status:
            self.xruns["output"] += 1
        try:
            block = self._playback_queue.get_nowait()
            if block.shape != outdata.shape:
                outdata.fill(0)
            else:
                outdata[:] = block
        except queue.Empty:
            outdata.fill(0)

    def _worker_loop(self) -> None:
        while not self._worker_stop.is_set():
            try:
                chunk = self._capture_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                loop_started_ns = time.perf_counter_ns()
                self._block_index += 1
                processor = self._processor_for_next_block()
                processing_started_ns = time.perf_counter_ns()
                processed = processor.process(chunk)
                processing_duration_ms = (time.perf_counter_ns() - processing_started_ns) / 1_000_000.0
                self._processing_duration_ms = (
                    processing_duration_ms
                    if self._processing_duration_ms <= 0.0
                    else 0.9 * self._processing_duration_ms + 0.1 * processing_duration_ms
                )
                processed = np.asarray(processed, dtype=np.float32)
                self._record_first_processed_block(processor, chunk, processed, processing_duration_ms)
                self._put_drop_oldest(self._playback_queue, processed, xrun_key="worker")
                self._put_drop_oldest(self._monitor_queue, processed, xrun_key=None)
                loop_duration_ms = (time.perf_counter_ns() - loop_started_ns) / 1_000_000.0
                self._loop_iteration_duration_ms = (
                    loop_duration_ms
                    if self._loop_iteration_duration_ms <= 0.0
                    else 0.9 * self._loop_iteration_duration_ms + 0.1 * loop_duration_ms
                )
            except Exception:
                self.xruns["worker"] += 1

    def _put_drop_oldest(self, q: queue.Queue[np.ndarray], block: np.ndarray, xrun_key: Optional[str]) -> None:
        try:
            q.put_nowait(block)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(block)
            except queue.Full:
                if xrun_key is not None:
                    self.xruns[xrun_key] += 1

    @staticmethod
    def _drain_queue(q: queue.Queue[np.ndarray]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
