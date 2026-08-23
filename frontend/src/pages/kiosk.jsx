import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import { useOutletContext } from "react-router-dom";

import WebcamCapture from "../components/WebcamCapture";
import { kioskScan } from "../api";
import { formatDurationMinutes, formatDurationSeconds } from "../utils/duration";

// Burst capture: instead of one frame per scan, grab a few frames a
// short delay apart. A person walking past is much more likely to
// produce a blurry/awkward frame than someone standing still -- the
// backend scores all of them and only runs the expensive liveness/
// recognition pipeline on the best one.
const BURST_FRAME_COUNT = 3;
const BURST_FRAME_DELAY_MS = 120;

// Motion detection: sample small, cheap low-res frames from the video
// several times a second and compare consecutive frames. A scan only
// fires when the frame actually changed enough to suggest someone
// entered, instead of polling blindly on a fixed clock regardless of
// whether anyone's there.

const MOTION_SAMPLE_WIDTH = 64;
const MOTION_SAMPLE_HEIGHT = 48;
// Old — remove:
// const MOTION_THRESHOLD = 18;

// New — per-pixel threshold for "this pixel changed", and what fraction
// of the sampled frame needs to change before we call it motion. Much
// more sensitive to someone entering from an edge than a single
// whole-frame average, which dilutes localized movement.
const PIXEL_DIFF_THRESHOLD = 25;
const MOTION_FRACTION_THRESHOLD = 0.015; // 1.5% of sampled pixels changed
const MOTION_CHECK_INTERVAL_MS = 150; // slightly faster polling too
const MOTION_SCAN_COOLDOWN_MS = 1500; // minimum gap between motion-triggered scans

// Even with motion detection, run an occasional scan anyway as a safety
// net -- e.g. if someone was already standing still in frame before the
// motion loop started, pure frame-differencing would never trigger.
const FALLBACK_SCAN_INTERVAL_MS = 8000;

const RESULT_LABELS = {
  check_in: (result) =>
    `${result.employee_name} checked in — ${result.status}`,

  check_out: (result) =>
    `${result.employee_name} checked out`,

  no_check_in: (result) =>
    `${result.employee_name} has not checked in today`,

  already_done: (result) =>
    `${result.employee_name} already checked out today`,

  too_soon: (result) =>
    `${result.employee_name} is already checked in`,

  cooldown: () =>
    "Person was recently processed",

  visitor_check_in: () =>
    "Visitor checked in",

  visitor_check_out: (result) =>
    `Visitor checked out after ${
      result.duration_seconds != null
        ? formatDurationSeconds(result.duration_seconds)
        : formatDurationMinutes(result.duration_minutes)
    }`,

  visitor_too_soon: () =>
    "Visitor is already checked in",

  visitor_no_session: () =>
    "No matching visitor check-in was found",

  spoof_suspected: (result) =>
    result.message || "Liveness check failed",

  processing_error: (result) =>
    result.message || "Face processing failed",
};

const RESULT_TONES = {
  check_in: "alert-success",
  check_out: "alert-success",

  visitor_check_in: "alert-info",
  visitor_check_out: "alert-success",

  no_check_in: "alert-danger",
  already_done: "alert-info",
  too_soon: "alert-info",
  cooldown: "alert-info",
  visitor_too_soon: "alert-info",
  visitor_no_session: "alert-danger",

  spoof_suspected: "alert-danger",
  processing_error: "alert-danger",
};

function Kiosk() {
  const { selectedCamera } = useOutletContext();

  const cameraRef = useRef(null);
  const requestRunningRef = useRef(false);

  const fallbackTimeoutRef = useRef(null);
  const motionTimeoutRef = useRef(null);
  const motionCanvasRef = useRef(null);
  const previousFrameRef = useRef(null);
  const lastScanAtRef = useRef(0);

  // Holds the latest scanFrame function so the motion-detection loop
  // (which runs on its own timer) always calls the current version,
  // not a stale closure from an earlier render.
  const scanFrameRef = useRef(null);

  const [cameraReady, setCameraReady] =
    useState(false);

  const [facesDetected, setFacesDetected] =
    useState(0);

  const [motionActive, setMotionActive] =
    useState(false);

  const [events, setEvents] = useState([]);
  const [error, setError] = useState("");
  const [lastScanTime, setLastScanTime] =
    useState(null);

  const addEvents = useCallback((results) => {
    const hiddenResults = new Set([
      "cooldown",
      "too_soon",
      "too_blurry",
    ]);

    const meaningfulResults = results.filter(
      (result) =>
        !hiddenResults.has(result.result)
    );

    if (meaningfulResults.length === 0) {
      return;
    }

    const newEvents = meaningfulResults.map(
      (result) => {
        const createLabel =
          RESULT_LABELS[result.result] ||
          (() =>
            result.message ||
            result.result ||
            "Unknown result");

        return {
          id: `${Date.now()}-${Math.random()}`,
          time: new Date().toLocaleTimeString(),
          text: createLabel(result),
          tone:
            RESULT_TONES[result.result] ||
            "alert-info",
        };
      }
    );

    setEvents((previousEvents) =>
      [...newEvents, ...previousEvents].slice(
        0,
        30
      )
    );
  }, []);

  const handleCameraReady = useCallback(() => {
    setCameraReady(true);
    setError("");
  }, []);

  const handleCameraError = useCallback(
    (cameraError) => {
      setCameraReady(false);

      setError(
        cameraError?.message ||
          "Could not access the camera."
      );
    },
    []
  );

  // --- Scan execution (burst capture + backend call) ---
  useEffect(() => {
    if (!cameraReady || !selectedCamera) {
      scanFrameRef.current = null;
      return undefined;
    }

    let cancelled = false;

    const captureBurst = async () => {
      const images = [];

      for (let i = 0; i < BURST_FRAME_COUNT; i++) {
        const shot = cameraRef.current?.capture();

        if (shot) {
          images.push(shot);
        }

        if (i < BURST_FRAME_COUNT - 1) {
          await new Promise((resolve) =>
            window.setTimeout(resolve, BURST_FRAME_DELAY_MS)
          );
        }
      }

      return images;
    };

    const scanFrame = async () => {
      if (cancelled || requestRunningRef.current) {
        return;
      }

      if (document.visibilityState !== "visible") {
        return;
      }

      requestRunningRef.current = true; // set BEFORE capturing, closes the race window

      try {
        const images = await captureBurst();

        if (cancelled || images.length === 0) {
          return;
        }

        lastScanAtRef.current = Date.now();

        const response = await kioskScan({
          images,
          camera: selectedCamera.name,
          direction: selectedCamera.direction,
        });

        if (cancelled) {
          return;
        }

        setError("");
        setFacesDetected(response.faces_detected ?? 0);
        setLastScanTime(new Date());

        if (Array.isArray(response.results)) {
          addEvents(response.results);
        }
      } catch (requestError) {
        if (cancelled) {
          return;
        }

        console.error("Kiosk scan failed:", requestError);

        const message =
          requestError.response?.data?.detail ||
          requestError.response?.data?.message ||
          requestError.message ||
          "Could not connect to the backend.";

        setError(message);
      } finally {
        requestRunningRef.current = false;
      }
    };

    scanFrameRef.current = scanFrame;

    return () => {
      cancelled = true;
      scanFrameRef.current = null;
    };
  }, [cameraReady, selectedCamera, addEvents]);

  // --- Fallback heartbeat: scan periodically regardless of motion, as
  // a safety net for someone already standing still in frame ---
  useEffect(() => {
    if (!cameraReady || !selectedCamera) {
      return undefined;
    }

    let cancelled = false;

    const tick = () => {
      if (cancelled) {
        return;
      }

      scanFrameRef.current?.();

      fallbackTimeoutRef.current = window.setTimeout(
        tick,
        FALLBACK_SCAN_INTERVAL_MS
      );
    };

    fallbackTimeoutRef.current = window.setTimeout(
      tick,
      FALLBACK_SCAN_INTERVAL_MS
    );

    return () => {
      cancelled = true;
      if (fallbackTimeoutRef.current) {
        window.clearTimeout(fallbackTimeoutRef.current);
      }
    };
  }, [cameraReady, selectedCamera]);

  // --- Motion detection: sample small frames, diff against the
  // previous one, trigger an immediate scan when motion crosses the
  // threshold (subject to its own short cooldown) ---
  useEffect(() => {
    if (!cameraReady || !selectedCamera) {
      return undefined;
    }

    let cancelled = false;

    if (!motionCanvasRef.current) {
      motionCanvasRef.current = document.createElement("canvas");
    }

    const canvas = motionCanvasRef.current;
    canvas.width = MOTION_SAMPLE_WIDTH;
    canvas.height = MOTION_SAMPLE_HEIGHT;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    previousFrameRef.current = null;

    const checkMotion = () => {
      if (cancelled) {
        return;
      }

      const video = cameraRef.current?.getVideoElement?.();

      if (video && video.readyState >= 2) {
        ctx.drawImage(video, 0, 0, MOTION_SAMPLE_WIDTH, MOTION_SAMPLE_HEIGHT);
        const frame = ctx.getImageData(
          0, 0, MOTION_SAMPLE_WIDTH, MOTION_SAMPLE_HEIGHT
        ).data;

        const prev = previousFrameRef.current;

        if (prev) {
          let changedPixels = 0;
          const pixelCount = frame.length / 4;

          for (let i = 0; i < frame.length; i += 4) {
            const currLum = (frame[i] + frame[i + 1] + frame[i + 2]) / 3;
            const prevLum = (prev[i] + prev[i + 1] + prev[i + 2]) / 3;
            if (Math.abs(currLum - prevLum) > PIXEL_DIFF_THRESHOLD) {
              changedPixels++;
            }
          }

          const changedFraction = changedPixels / pixelCount;
          const detected = changedFraction > MOTION_FRACTION_THRESHOLD;
          setMotionActive(detected);

          const now = Date.now();
          const cooledDown =
            now - lastScanAtRef.current > MOTION_SCAN_COOLDOWN_MS;

          if (detected && cooledDown && !requestRunningRef.current) {
            scanFrameRef.current?.();
          }
        }

        previousFrameRef.current = frame;
      }

      motionTimeoutRef.current = window.setTimeout(
        checkMotion,
        MOTION_CHECK_INTERVAL_MS
      );
    };

    checkMotion();

    return () => {
      cancelled = true;
      if (motionTimeoutRef.current) {
        window.clearTimeout(motionTimeoutRef.current);
      }
    };
  }, [cameraReady, selectedCamera]);

  return (
    <div className="checkin-layout">
      <section>
        <h2>Kiosk Mode</h2>

        <WebcamCapture
          ref={cameraRef}
          onReady={handleCameraReady}
          onError={handleCameraError}
        />

        <div className="kiosk-status-card">
          <p>
            Camera:{" "}
            <strong>{selectedCamera.name}</strong>
          </p>

          <p>
            Action:{" "}
            <strong>
              {selectedCamera.direction === "in" ? "Check In" : "Check Out"}
            </strong>
          </p>

          <p>
            Status:{" "}
            <strong>
              {cameraReady ? "Watching continuously" : "Waiting for camera"}
            </strong>
          </p>

          <p>
            Motion:{" "}
            <strong>{motionActive ? "Detected" : "None"}</strong>
          </p>

          <p>
            Faces in last frame:{" "}
            <strong>{facesDetected}</strong>
          </p>

          {lastScanTime && (
            <p>
              Last scan:{" "}
              <strong>{lastScanTime.toLocaleTimeString()}</strong>
            </p>
          )}
        </div>

        {error && (
          <div className="alert alert-danger">
            <strong>Error:</strong> {error}
          </div>
        )}

        <p className="hint">
          When main gate in is selected, recognized employees are checked in.
          When main gate out is selected, recognized employees are checked out.
        </p>
      </section>

      <section>
        <div className="activity-heading">
          <h3>Recent activity</h3>

          {events.length > 0 && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setEvents([])}
            >
              Clear
            </button>
          )}
        </div>

        {events.length === 0 && (
          <p className="hint">No attendance events detected yet.</p>
        )}

        {events.map((event) => (
          <div key={event.id} className={`alert ${event.tone}`}>
            <span className="hint" style={{ marginRight: 8 }}>
              {event.time}
            </span>
            {event.text}
          </div>
        ))}
      </section>
    </div>
  );
}

export default Kiosk;
