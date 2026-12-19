from __future__ import annotations

import ctypes
import queue
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Any, Iterator, Optional

import numpy as np
import soundcard as sc
import sounddevice as sd

from .processors import AudioProcessor, PassthroughProcessor
from earloop.utils.logging_utils import setup_logger


MAX_CAPTURE_ANOMALY_LOGS = 4
CAPTURE_BUFFER_DURATION_MS = 10.0
MIN_CAPTURE_BUFFER_FRAMES = 128
CAPTURE_RING_BLOCKS = 4
PLAYBACK_RING_BLOCKS = 4
PLAYBACK_PREBUFFER_BLOCKS = 2


class _FrameRingBuffer:
    """Bounded, thread-safe frames x channels ring buffer."""

    def __init__(self, capacity_frames: int, channels: int):
        self.capacity_frames = max(1, int(capacity_frames))
        self.channels = int(channels)
        self._data = np.zeros((self.capacity_frames, self.channels), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._available = 0
        self._condition = threading.Condition()

    @property
    def available_frames(self) -> int:
        with self._condition:
            return self._available

    def write(self, frames: np.ndarray) -> int:
        """Write frames, dropping the oldest frames if needed; return dropped count."""
        data = np.asarray(frames, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != self.channels:
            raise ValueError(f"Expected frames x {self.channels} channels, got {data.shape}")
        incoming_frames = int(data.shape[0])
        if incoming_frames <= 0:
            return 0

        dropped = 0
        if incoming_frames > self.capacity_frames:
            dropped += incoming_frames - self.capacity_frames
            data = data[-self.capacity_frames :]
            incoming_frames = self.capacity_frames

        with self._condition:
            required = self._available + incoming_frames - self.capacity_frames
            if required > 0:
                self._read_pos = (self._read_pos + required) % self.capacity_frames
                self._available -= required
                dropped += required

            first = min(incoming_frames, self.capacity_frames - self._write_pos)
            self._data[self._write_pos : self._write_pos + first] = data[:first]
            remaining = incoming_frames - first
            if remaining:
                self._data[:remaining] = data[first:]
            self._write_pos = (self._write_pos + incoming_frames) % self.capacity_frames
            self._available += incoming_frames
            self._condition.notify_all()
        return dropped

    def read(
        self,
        max_frames: int,
        *,
        wait: bool = False,
        stop_event: threading.Event | None = None,
        timeout: float | None = None,
    ) -> np.ndarray:
        """Read up to max_frames without requiring that many frames to be present."""
        requested = max(0, int(max_frames))
        if requested == 0:
            return np.zeros((0, self.channels), dtype=np.float32)

        with self._condition:
            if wait and self._available == 0:
                deadline = None if timeout is None else time.monotonic() + timeout
                while self._available == 0 and not (stop_event and stop_event.is_set()):
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0.0:
                        break
                    self._condition.wait(remaining)

            frame_count = min(requested, self._available)
            result = np.empty((frame_count, self.channels), dtype=np.float32)
            first = min(frame_count, self.capacity_frames - self._read_pos)
            result[:first] = self._data[self._read_pos : self._read_pos + first]
            remaining = frame_count - first
            if remaining:
                result[first:] = self._data[:remaining]
            self._read_pos = (self._read_pos + frame_count) % self.capacity_frames
            self._available -= frame_count
            return result

    def wait_for_frames(self, minimum_frames: int, stop_event: threading.Event, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._available < minimum_frames and not stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._condition.wait(remaining)
            return self._available >= minimum_frames

    def wake_all(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def clear(self) -> None:
        with self._condition:
            self._data.fill(0.0)
            self._read_pos = 0
            self._write_pos = 0
            self._available = 0
            self._condition.notify_all()


@dataclass
class _TransportSession:
    generation: int
    capture_ring: _FrameRingBuffer
    playback_ring: _FrameRingBuffer
    capture_stop: threading.Event = field(default_factory=threading.Event)
    worker_stop: threading.Event = field(default_factory=threading.Event)
    capture_ready: threading.Event = field(default_factory=threading.Event)
    prebuffer_ready: threading.Event = field(default_factory=threading.Event)
    capture_error: BaseException | None = None
    started_at_ns: int = field(default_factory=time.perf_counter_ns)
    playback_started_at_ns: int | None = None
    block_index: int = 0
    capture_packet_count: int = 0
    capture_frames_received: int = 0
    processed_frames: int = 0
    playback_frames_requested: int = 0
    playback_frames_consumed: int = 0
    capture_discontinuities: int = 0
    capture_warning_count: int = 0
    playback_underruns: int = 0
    playback_underrun_frames: int = 0
    output_status_events: int = 0
    capture_ring_overflows: int = 0
    capture_dropped_frames: int = 0
    playback_ring_overflows: int = 0
    playback_dropped_frames: int = 0
    monitor_dropped_chunks: int = 0
    monitor_dropped_frames: int = 0
    worker_errors: int = 0
    playback_fill_min: int | None = None
    playback_fill_max: int = 0
    playback_fill_total: int = 0
    playback_fill_samples: int = 0

    def record_playback_fill(self, frames: int) -> None:
        fill = max(0, int(frames))
        self.playback_fill_min = fill if self.playback_fill_min is None else min(self.playback_fill_min, fill)
        self.playback_fill_max = max(self.playback_fill_max, fill)
        self.playback_fill_total += fill
        self.playback_fill_samples += 1


class _SoundcardNumpyCompat:
    """Keep SoundCard 0.4.5 working with NumPy 2.x binary buffers."""

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)

    @staticmethod
    def fromstring(value: Any, dtype: Any = float, count: int = -1, sep: str = "") -> np.ndarray:
        if not sep:
            return np.frombuffer(value, dtype=dtype, count=count)
        return np.fromstring(value, dtype=dtype, count=count, sep=sep)


def _install_soundcard_numpy_compat() -> None:
    """Patch only SoundCard's NumPy reference, without changing NumPy globally."""
    try:
        from soundcard import mediafoundation
    except ImportError:
        return
    if mediafoundation.numpy is np:
        mediafoundation.numpy = _SoundcardNumpyCompat()


class WindowsLoopbackAudioEngine:
    """
    Windows-only real-time bridge:
      WASAPI render loopback capture -> processor -> playback device

    Capture is done via `soundcard` to avoid the current PortAudio loopback
    limitation. Processing and playback stay aligned with the existing
    EarLoop pipeline expectations.
    """

    def __init__(
        self,
        loopback_endpoint_id: str,
        playback_device: int,
        samplerate: int,
        channels: int = 2,
        blocksize: int = 1024,
        dtype: str = "float32",
        latency: str = "low",
        queue_blocks: int = 16,
        processor: Optional[AudioProcessor] = None,
    ):
        self._logger = setup_logger("earloop.windows-loopback")
        self.loopback_endpoint_id = loopback_endpoint_id
        self.playback_device = playback_device
        self.samplerate = int(samplerate)
        self.channels = int(channels)
        self.blocksize = int(blocksize)
        self.dtype = dtype
        self.latency = latency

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
        self._capture_duration_ms = 0.0
        self._processing_duration_ms = 0.0
        self._loop_iteration_duration_ms = 0.0

        self._monitor_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_blocks * 4)
        self._capture_buffer_frames = max(
            MIN_CAPTURE_BUFFER_FRAMES,
            int(round(self.samplerate * CAPTURE_BUFFER_DURATION_MS / 1000.0)),
        )
        self._capture_ring_capacity_frames = self.blocksize * CAPTURE_RING_BLOCKS
        self._playback_ring_capacity_frames = self.blocksize * PLAYBACK_RING_BLOCKS
        self._playback_prebuffer_frames = min(
            self._playback_ring_capacity_frames,
            self.blocksize * PLAYBACK_PREBUFFER_BLOCKS,
        )

        self._streams_lock = threading.RLock()
        self._running = False
        self._generation = 0
        self._session: _TransportSession | None = None
        self._worker: Optional[threading.Thread] = None
        self._capture_worker: Optional[threading.Thread] = None
        self._output_stream = None
        self._capture_anomaly_logs = 0

    def set_processor(
        self,
        processor: AudioProcessor,
        *,
        reason: str = "unspecified",
        signature: str | None = None,
    ) -> bool:
        """Stage a processor for an atomic swap at the next block boundary."""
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
        block_index: int,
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
                "blockIndex": block_index,
                "processingDurationMs": processing_duration_ms,
                "inputRms": input_rms,
                "outputRms": output_rms,
            }
            self._first_processed_pending = False

    def get_debug_snapshot(self) -> dict[str, Any]:
        with self._streams_lock:
            output_stream = self._output_stream
            session = self._session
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
            now_ns = time.perf_counter_ns()
            elapsed_seconds = (
                max(0.0, (now_ns - session.started_at_ns) / 1_000_000_000.0)
                if session is not None
                else 0.0
            )
            playback_elapsed_seconds = (
                max(0.0, (now_ns - session.playback_started_at_ns) / 1_000_000_000.0)
                if session is not None and session.playback_started_at_ns is not None
                else 0.0
            )
            capture_buffered_frames = session.capture_ring.available_frames if session is not None else 0
            playback_buffered_frames = session.playback_ring.available_frames if session is not None else 0
            fill_average = (
                session.playback_fill_total / session.playback_fill_samples
                if session is not None and session.playback_fill_samples
                else 0.0
            )
            capture_discontinuities = session.capture_discontinuities if session is not None else 0
            playback_underruns = session.playback_underruns if session is not None else 0
            output_status_events = session.output_status_events if session is not None else 0
            worker_errors = session.worker_errors if session is not None else 0
            return {
                "running": self._running,
                "captureBackend": "windows_loopback_soundcard",
                "loopbackEndpointId": self.loopback_endpoint_id,
                "playbackDevice": self.playback_device,
                "samplerate": self.samplerate,
                "channels": self.channels,
                "blocksize": self.blocksize,
                "blockIndex": session.block_index if session is not None else 0,
                "blockDurationMs": self.blocksize * 1000.0 / self.samplerate,
                "captureReadMode": "available_wasapi_packet",
                "captureBufferFrames": self._capture_buffer_frames,
                "sessionGeneration": session.generation if session is not None else None,
                "prebufferReady": session.prebuffer_ready.is_set() if session is not None else False,
                "captureError": str(session.capture_error) if session is not None and session.capture_error else None,
                "captureDurationMs": self._capture_duration_ms,
                "processingDurationMs": self._processing_duration_ms,
                "loopIterationDurationMs": self._loop_iteration_duration_ms,
                "captureBacklogFrames": capture_buffered_frames,
                "captureBacklogMs": capture_buffered_frames * 1000.0 / self.samplerate,
                "playbackBacklogFrames": playback_buffered_frames,
                "playbackBacklogMs": playback_buffered_frames * 1000.0 / self.samplerate,
                "captureRingCapacityFrames": self._capture_ring_capacity_frames,
                "captureRingCapacityMs": self._capture_ring_capacity_frames * 1000.0 / self.samplerate,
                "playbackRingCapacityFrames": self._playback_ring_capacity_frames,
                "playbackRingCapacityMs": self._playback_ring_capacity_frames * 1000.0 / self.samplerate,
                "playbackPrebufferTargetFrames": self._playback_prebuffer_frames,
                "playbackPrebufferTargetMs": self._playback_prebuffer_frames * 1000.0 / self.samplerate,
                "currentBufferedFrames": playback_buffered_frames,
                "currentBufferedMs": playback_buffered_frames * 1000.0 / self.samplerate,
                "minBufferedFrames": session.playback_fill_min if session is not None else None,
                "minBufferedMs": (
                    session.playback_fill_min * 1000.0 / self.samplerate
                    if session is not None and session.playback_fill_min is not None
                    else None
                ),
                "peakBufferedFrames": session.playback_fill_max if session is not None else 0,
                "peakBufferedMs": (session.playback_fill_max if session is not None else 0) * 1000.0 / self.samplerate,
                "averageBufferedFrames": fill_average,
                "averageBufferedMs": fill_average * 1000.0 / self.samplerate,
                "elapsedTimeSeconds": elapsed_seconds,
                "playbackElapsedTimeSeconds": playback_elapsed_seconds,
                "captureFramesReceived": session.capture_frames_received if session is not None else 0,
                "capturePacketCount": session.capture_packet_count if session is not None else 0,
                "processedFrames": session.processed_frames if session is not None else 0,
                "playbackFramesRequested": session.playback_frames_requested if session is not None else 0,
                "playbackFramesConsumed": session.playback_frames_consumed if session is not None else 0,
                "effectiveCaptureFramesPerSecond": (
                    session.capture_frames_received / elapsed_seconds
                    if session is not None and elapsed_seconds > 0.0
                    else 0.0
                ),
                "effectivePlaybackFramesPerSecond": (
                    session.playback_frames_requested / playback_elapsed_seconds
                    if session is not None and playback_elapsed_seconds > 0.0
                    else 0.0
                ),
                "captureDiscontinuityCount": capture_discontinuities,
                "captureWarningCount": session.capture_warning_count if session is not None else 0,
                "playbackUnderrunCount": playback_underruns,
                "playbackUnderrunFrames": session.playback_underrun_frames if session is not None else 0,
                "outputStatusEventCount": output_status_events,
                "captureRingOverflowCount": session.capture_ring_overflows if session is not None else 0,
                "captureDroppedFrames": session.capture_dropped_frames if session is not None else 0,
                "playbackRingOverflowCount": session.playback_ring_overflows if session is not None else 0,
                "playbackDroppedFrames": session.playback_dropped_frames if session is not None else 0,
                "ringOverflowCount": (
                    session.capture_ring_overflows + session.playback_ring_overflows if session is not None else 0
                ),
                "droppedFrames": (
                    session.capture_dropped_frames + session.playback_dropped_frames if session is not None else 0
                ),
                "monitorDroppedChunks": session.monitor_dropped_chunks if session is not None else 0,
                "monitorDroppedFrames": session.monitor_dropped_frames if session is not None else 0,
                "dtype": self.dtype,
                "latency": self.latency,
                "processorClass": processor.__class__.__name__ if processor is not None else None,
                **processor_diagnostics,
                "outputStreamActive": bool(getattr(output_stream, "active", False)) if output_stream is not None else False,
                "monitorQueueSize": self._monitor_queue.qsize(),
                "xruns": {
                    "input": capture_discontinuities,
                    "output": playback_underruns + output_status_events,
                    "worker": worker_errors,
                },
            }

    def start(self) -> None:
        with self._streams_lock:
            if self._running:
                return
            self._generation += 1
            session = _TransportSession(
                generation=self._generation,
                capture_ring=_FrameRingBuffer(self._capture_ring_capacity_frames, self.channels),
                playback_ring=_FrameRingBuffer(self._playback_ring_capacity_frames, self.channels),
            )
            self._session = session
            self._drain_queue(self._monitor_queue)
            self._capture_anomaly_logs = 0

            try:
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    args=(session,),
                    name=f"audio-worker-{session.generation}",
                    daemon=True,
                )
                self._worker.start()
                self._capture_worker = threading.Thread(
                    target=self._capture_loop,
                    args=(session,),
                    name=f"audio-loopback-capture-{session.generation}",
                    daemon=True,
                )
                self._capture_worker.start()
                if not session.capture_ready.wait(timeout=5.0):
                    session.capture_stop.set()
                    raise RuntimeError("Windows loopback capture did not produce its first audio packet in time")
                if session.capture_error is not None:
                    session.capture_stop.set()
                    raise RuntimeError(str(session.capture_error)) from session.capture_error
                if not session.playback_ring.wait_for_frames(
                    self._playback_prebuffer_frames,
                    session.worker_stop,
                    timeout=5.0,
                ):
                    if session.capture_error is not None:
                        raise RuntimeError(str(session.capture_error)) from session.capture_error
                    raise RuntimeError("Windows loopback processing did not fill the playback prebuffer in time")
                session.prebuffer_ready.set()

                self._output_stream = sd.OutputStream(
                    device=self.playback_device,
                    samplerate=self.samplerate,
                    blocksize=self.blocksize,
                    channels=self.channels,
                    dtype=self.dtype,
                    latency=self.latency,
                    callback=lambda outdata, frames, time_info, status: self._output_callback(
                        session,
                        outdata,
                        frames,
                        time_info,
                        status,
                    ),
                )
                session.playback_started_at_ns = time.perf_counter_ns()
                self._output_stream.start()
                self._running = True
            except Exception:
                session.capture_stop.set()
                session.worker_stop.set()
                session.capture_ring.wake_all()
                session.playback_ring.wake_all()
                if self._output_stream is not None:
                    try:
                        self._output_stream.close()
                    finally:
                        self._output_stream = None
                if self._capture_worker is not None:
                    self._capture_worker.join(timeout=2.0)
                    self._capture_worker = None
                if self._worker is not None:
                    self._worker.join(timeout=1.0)
                    self._worker = None
                session.capture_ring.clear()
                session.playback_ring.clear()
                self._drain_queue(self._monitor_queue)
                raise

    def stop(self) -> None:
        with self._streams_lock:
            session = self._session
            if session is not None:
                session.capture_stop.set()
                session.worker_stop.set()
                session.capture_ring.wake_all()
                session.playback_ring.wake_all()

            if self._output_stream is not None:
                try:
                    self._output_stream.stop()
                finally:
                    self._output_stream.close()
            self._output_stream = None
            self._running = False

        if self._capture_worker is not None:
            self._capture_worker.join(timeout=2.0)
            self._capture_worker = None
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None

        if session is not None:
            session.capture_ring.clear()
            session.playback_ring.clear()
        self._drain_queue(self._monitor_queue)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "WindowsLoopbackAudioEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def iter_monitor(self) -> Iterator[np.ndarray]:
        while self._running or not self._monitor_queue.empty():
            try:
                yield self._monitor_queue.get(timeout=0.2)
            except queue.Empty:
                if not self._running:
                    break

    def _capture_loop(self, session: _TransportSession) -> None:
        ole32 = ctypes.windll.ole32
        first_record_logged = False
        ole32.CoInitialize(None)
        try:
            _install_soundcard_numpy_compat()
            self._logger.info(
                "capture worker starting: endpoint_id=%s samplerate=%s channels=%s capture_buffer_frames=%s playback_device=%s generation=%s",
                self.loopback_endpoint_id,
                self.samplerate,
                self.channels,
                self._capture_buffer_frames,
                self.playback_device,
                session.generation,
            )
            soundcard_spec = find_spec("soundcard")
            microphone = sc.get_microphone(self.loopback_endpoint_id, include_loopback=True)
            if microphone is None:
                raise RuntimeError(f"Loopback endpoint is unavailable: {self.loopback_endpoint_id}")
            if not getattr(microphone, "isloopback", False):
                raise RuntimeError(f"Selected endpoint is not a loopback capture source: {self.loopback_endpoint_id}")
            self._logger.info(
                "loopback capture runtime: endpoint_id=%s microphone_id=%s microphone_name=%s is_loopback=%s soundcard_module=%s soundcard_spec_origin=%s",
                self.loopback_endpoint_id,
                getattr(microphone, "id", None),
                getattr(microphone, "name", None),
                bool(getattr(microphone, "isloopback", False)),
                getattr(sc, "__file__", None),
                getattr(soundcard_spec, "origin", None),
            )
            self._logger.info(
                "opening loopback recorder: endpoint_id=%s samplerate=%s channels=%s buffer_frames=%s read_mode=available_packet",
                self.loopback_endpoint_id,
                self.samplerate,
                self.channels,
                self._capture_buffer_frames,
            )

            with microphone.recorder(
                samplerate=self.samplerate,
                channels=self.channels,
                blocksize=self._capture_buffer_frames,
            ) as recorder:
                self._logger.info(
                    "loopback recorder opened: recorder_type=%s endpoint_id=%s",
                    recorder.__class__.__name__,
                    self.loopback_endpoint_id,
                )
                self._logger.info("entering capture loop: endpoint_id=%s", self.loopback_endpoint_id)
                soundcard_warning_type = getattr(sc, "SoundcardRuntimeWarning", RuntimeWarning)
                while not session.capture_stop.is_set() and self._session is session:
                    if not first_record_logged:
                        self._logger.info(
                            "before first record call: endpoint_id=%s numframes=available",
                            self.loopback_endpoint_id,
                        )
                    capture_started_ns = time.perf_counter_ns()
                    with warnings.catch_warnings(record=True) as captured_warnings:
                        warnings.simplefilter("always", soundcard_warning_type)
                        chunk = recorder.record(numframes=None)
                    if session.capture_stop.is_set() or self._session is not session:
                        break
                    capture_duration_ms = (time.perf_counter_ns() - capture_started_ns) / 1_000_000.0
                    self._capture_duration_ms = (
                        capture_duration_ms
                        if self._capture_duration_ms <= 0.0
                        else 0.9 * self._capture_duration_ms + 0.1 * capture_duration_ms
                    )
                    if not first_record_logged:
                        self._log_first_record_result(chunk)
                        first_record_logged = True
                    for captured_warning in captured_warnings:
                        session.capture_warning_count += 1
                        if "data discontinuity in recording" in str(captured_warning.message).casefold():
                            session.capture_discontinuities += 1
                    self._log_record_anomalies(chunk)
                    chunk = self._normalize_chunk(chunk)
                    frame_count = int(chunk.shape[0])
                    if frame_count <= 0:
                        continue
                    session.capture_packet_count += 1
                    session.capture_frames_received += frame_count
                    dropped = session.capture_ring.write(chunk)
                    if dropped:
                        session.capture_ring_overflows += 1
                        session.capture_dropped_frames += dropped
                    if not session.capture_ready.is_set():
                        session.capture_ready.set()
        except BaseException as exc:
            session.capture_error = exc
            session.worker_stop.set()
            session.capture_ring.wake_all()
            session.capture_ready.set()
            self._logger.exception(
                "capture worker failed: type=%s message=%s traceback=%s",
                type(exc).__name__,
                exc,
                traceback.format_exc(),
            )
            raise
        finally:
            self._logger.info(
                "capture worker stopping: endpoint_id=%s stop_requested=%s packets=%s generation=%s",
                self.loopback_endpoint_id,
                session.capture_stop.is_set(),
                session.capture_packet_count,
                session.generation,
            )
            ole32.CoUninitialize()
            self._logger.info("capture worker stopped: endpoint_id=%s", self.loopback_endpoint_id)

    def _normalize_chunk(self, chunk: np.ndarray) -> np.ndarray:
        data = np.asarray(chunk, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
        if data.shape[1] == self.channels:
            return data
        if data.shape[1] == 1 and self.channels == 2:
            return np.repeat(data, 2, axis=1)
        if data.shape[1] > self.channels:
            return data[:, :self.channels]
        if data.shape[1] == 0:
            return np.zeros((data.shape[0], self.channels), dtype=np.float32)
        repeats = (self.channels + data.shape[1] - 1) // data.shape[1]
        tiled = np.tile(data, (1, repeats))
        return tiled[:, :self.channels]

    def _log_first_record_result(self, chunk: Any) -> None:
        if chunk is None:
            self._logger.warning("after first record call: returned=None")
            return
        shape = getattr(chunk, "shape", None)
        dtype = getattr(chunk, "dtype", None)
        ndim = getattr(chunk, "ndim", None)
        frame_count = int(shape[0]) if shape is not None and len(shape) > 0 else None
        self._logger.info(
            "after first record call: type=%s shape=%s ndim=%s dtype=%s frames=%s",
            type(chunk).__name__,
            shape,
            ndim,
            dtype,
            frame_count,
        )

    def _log_record_anomalies(self, chunk: Any) -> None:
        if self._capture_anomaly_logs >= MAX_CAPTURE_ANOMALY_LOGS:
            return
        if chunk is None:
            self._capture_anomaly_logs += 1
            self._logger.warning("loopback record anomaly: returned None")
            return
        shape = getattr(chunk, "shape", None)
        ndim = getattr(chunk, "ndim", None)
        if shape is None or ndim is None:
            self._capture_anomaly_logs += 1
            self._logger.warning("loopback record anomaly: unexpected non-array result type=%s", type(chunk).__name__)
            return
        if ndim not in (1, 2):
            self._capture_anomaly_logs += 1
            self._logger.warning("loopback record anomaly: unexpected shape=%s ndim=%s", shape, ndim)
            return
        frame_count = int(shape[0]) if len(shape) > 0 else 0
        if frame_count <= 0:
            self._capture_anomaly_logs += 1
            self._logger.warning("loopback record anomaly: zero frames shape=%s ndim=%s", shape, ndim)
            return
        if ndim == 2 and len(shape) > 1 and int(shape[1]) <= 0:
            self._capture_anomaly_logs += 1
            self._logger.warning("loopback record anomaly: empty channel axis shape=%s", shape)

    def _output_callback(self, session: _TransportSession, outdata, frames, time_info, status) -> None:
        del frames, time_info
        outdata.fill(0.0)
        if self._session is not session or session.worker_stop.is_set():
            return

        requested_frames = len(outdata)
        available_before_read = session.playback_ring.available_frames
        session.record_playback_fill(available_before_read)
        chunk = session.playback_ring.read(requested_frames)
        consumed_frames = int(chunk.shape[0])
        if consumed_frames:
            outdata[:consumed_frames] = chunk

        session.playback_frames_requested += requested_frames
        session.playback_frames_consumed += consumed_frames
        if consumed_frames < requested_frames:
            session.playback_underruns += 1
            session.playback_underrun_frames += requested_frames - consumed_frames
        if status:
            session.output_status_events += 1

    def _worker_loop(self, session: _TransportSession) -> None:
        while not session.worker_stop.is_set() and self._session is session:
            chunk = session.capture_ring.read(
                self.blocksize,
                wait=True,
                stop_event=session.worker_stop,
                timeout=0.2,
            )
            if chunk.shape[0] == 0:
                continue

            try:
                loop_started_ns = time.perf_counter_ns()
                if self._session is not session:
                    break
                session.block_index += 1
                processor = self._processor_for_next_block()
                processing_started_ns = time.perf_counter_ns()
                processed = processor.process(chunk)
                processing_duration_ms = (time.perf_counter_ns() - processing_started_ns) / 1_000_000.0
                self._processing_duration_ms = (
                    processing_duration_ms
                    if self._processing_duration_ms <= 0.0
                    else 0.9 * self._processing_duration_ms + 0.1 * processing_duration_ms
                )
                processed = self._normalize_chunk(np.asarray(processed, dtype=np.float32))
                if session.worker_stop.is_set() or self._session is not session:
                    break
                session.processed_frames += int(processed.shape[0])
                self._record_first_processed_block(
                    processor,
                    chunk,
                    processed,
                    processing_duration_ms,
                    session.block_index,
                )
                dropped = session.playback_ring.write(processed)
                if dropped:
                    session.playback_ring_overflows += 1
                    session.playback_dropped_frames += dropped
                playback_fill = session.playback_ring.available_frames
                session.record_playback_fill(playback_fill)
                if playback_fill >= self._playback_prebuffer_frames:
                    session.prebuffer_ready.set()
                if self._session is session:
                    self._put_monitor(session, processed)
                loop_duration_ms = (time.perf_counter_ns() - loop_started_ns) / 1_000_000.0
                self._loop_iteration_duration_ms = (
                    loop_duration_ms
                    if self._loop_iteration_duration_ms <= 0.0
                    else 0.9 * self._loop_iteration_duration_ms + 0.1 * loop_duration_ms
                )
            except Exception:
                session.worker_errors += 1

    def _put_monitor(self, session: _TransportSession, block: np.ndarray) -> None:
        try:
            self._monitor_queue.put_nowait(block)
            return
        except queue.Full:
            pass

        try:
            dropped = self._monitor_queue.get_nowait()
            session.monitor_dropped_chunks += 1
            session.monitor_dropped_frames += int(dropped.shape[0])
        except queue.Empty:
            pass
        try:
            self._monitor_queue.put_nowait(block)
        except queue.Full:
            session.monitor_dropped_chunks += 1
            session.monitor_dropped_frames += int(block.shape[0])

    @staticmethod
    def _drain_queue(q: queue.Queue[np.ndarray]) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break
