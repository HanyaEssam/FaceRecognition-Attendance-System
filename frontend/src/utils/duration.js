export const formatDurationSeconds = (value) => {
  if (value == null || value === "") return "—";

  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < 0) return "—";

  const totalSeconds = Math.round(parsed);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;

  if (hours > 0) {
    return `${hours}h ${String(minutes).padStart(2, "0")}m ${String(
      seconds
    ).padStart(2, "0")}s`;
  }

  if (minutes > 0) {
    return `${minutes}m ${String(seconds).padStart(2, "0")}s`;
  }

  return `${seconds}s`;
};

export const formatDurationMinutes = (value) => {
  if (value == null || value === "") return "—";
  return formatDurationSeconds(Number(value) * 60);
};
