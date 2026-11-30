// Calendar date (YYYY-MM-DD) in the browser's local timezone.
// Do not use toISOString() for this: it returns the UTC date, which in
// Egypt is still "yesterday" between midnight and 02:00/03:00.
export const localDateString = (value = new Date()) => {
  const date = new Date(value);
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(
    date.getDate()
  ).padStart(2, "0")}`;
};
