import { formatDurationMinutes, formatDurationSeconds } from "./duration";

// One place that turns a backend scan result (kiosk_service.py) into a
// message and alert tone, shared by the Kiosk and Check In/Out pages.
// Keep the keys in sync with the "result" values the backend returns.

const STATUS_TEXT = {
  on_time: "on time",
  late: "late",
  returned: "returned",
  present: "present",
};

const visitorDuration = (result) =>
  result.duration_seconds != null
    ? formatDurationSeconds(result.duration_seconds)
    : formatDurationMinutes(result.duration_minutes);

const RESULTS = {
  check_in: {
    tone: (result) => (result.status === "late" ? "alert-warning" : "alert-success"),
    text: (result) =>
      `${result.employee_name} checked in — ${STATUS_TEXT[result.status] || result.status}`,
  },
  check_out: {
    tone: "alert-success",
    text: (result) => `${result.employee_name} checked out`,
  },
  already_checked_in: {
    tone: "alert-info",
    text: (result) => `${result.employee_name} is already checked in`,
  },
  no_check_in: {
    tone: "alert-danger",
    text: (result) => `${result.employee_name} has no active check-in`,
  },
  too_soon: {
    tone: "alert-info",
    text: (result) =>
      `${result.employee_name} checked in ${Math.round(
        result.minutes_since_check_in ?? 0
      )} min ago — too soon to check out`,
  },
  cooldown: {
    tone: "alert-info",
    text: (result) =>
      result.employee_name
        ? `${result.employee_name} was just processed`
        : "This person was just processed",
  },
  blacklisted: {
    tone: "alert-danger",
    text: (result) =>
      result.message || `${result.employee_name} is blacklisted`,
  },
  visitor_check_in: {
    tone: "alert-info",
    text: (result) =>
      result.photo_saved === false
        ? "Visitor checked in (photo could not be saved)"
        : "Visitor checked in",
  },
  visitor_check_out: {
    tone: "alert-success",
    text: (result) => `Visitor checked out after ${visitorDuration(result)}`,
  },
  visitor_already_checked_in: {
    tone: "alert-info",
    text: () => "Visitor already has an active session",
  },
  visitor_too_soon: {
    tone: "alert-info",
    text: () => "Visitor checked in recently — too soon to check out",
  },
  visitor_no_session: {
    tone: "alert-warning",
    text: () => "No matching visitor check-in was found",
  },
  face_too_small: {
    tone: "alert-warning",
    text: () => "Face is too small — move closer to the camera",
  },
  too_blurry: {
    tone: "alert-warning",
    text: () => "Face is too blurry — hold still",
  },
  no_face: {
    tone: "alert-warning",
    text: (result) => result.message || "No face detected",
  },
  processing_error: {
    tone: "alert-danger",
    text: (result) => result.message || "Face processing failed",
  },
};

export function describeScanResult(result) {
  const entry = RESULTS[result.result];

  if (!entry) {
    return {
      text: result.message || result.result || "Unknown result",
      tone: "alert-danger",
    };
  }

  return {
    text: entry.text(result),
    tone: typeof entry.tone === "function" ? entry.tone(result) : entry.tone,
  };
}
