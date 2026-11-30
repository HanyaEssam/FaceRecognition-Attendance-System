import { useCallback, useEffect, useState } from "react";
import { getAttendance, getAttendanceSummary, getEmployees, exportCsvUrl, exportXlsxUrl } from "../api";
import { Search, Download, Printer, RotateCcw } from "lucide-react";
import { formatDurationMinutes, formatDurationSeconds } from "../utils/duration";
import { localDateString } from "../utils/dates";

// Every status log_check_in can record. A fixed list, so the dropdown does
// not shrink to the values present in the currently filtered rows.
const STATUSES = [
  ["on_time", "On time"],
  ["late", "Late"],
  ["returned", "Returned"],
  ["present", "Present"],
];

const todayFilters = () => ({
  start_date: localDateString(),
  end_date: localDateString(),
  search: "",
  department: "",
  status: "",
});

const EMPTY_FILTERS = { start_date: "", end_date: "", search: "", department: "", status: "" };

// Drop empty values so the API ignores them.
const toParams = (filters) =>
  Object.fromEntries(Object.entries(filters).filter(([, value]) => value));

const workTime = (seconds, hours) =>
  seconds != null
    ? formatDurationSeconds(seconds)
    : formatDurationMinutes(hours != null ? hours * 60 : null);

const outsideTime = (seconds, minutes) =>
  seconds != null ? formatDurationSeconds(seconds) : formatDurationMinutes(minutes);

function AttendanceLog() {
  const [records, setRecords] = useState([]);
  const [summary, setSummary] = useState([]);
  const [departments, setDepartments] = useState([]);
  // What the inputs show vs. what the table (and downloads) were loaded with.
  const [filters, setFilters] = useState(todayFilters);
  const [applied, setApplied] = useState(todayFilters);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const load = useCallback(async (nextFilters) => {
    setLoading(true);
    setError(null);
    try {
      const params = toParams(nextFilters);
      // The summary endpoint has no status filter and ignores it.
      const [recordData, summaryData] = await Promise.all([
        getAttendance(params),
        getAttendanceSummary(params),
      ]);
      setRecords(recordData);
      setSummary(summaryData);
      setApplied(nextFilters);
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message || "Could not load attendance.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load(todayFilters());
    // Departments come from the employee list, not from the filtered rows.
    getEmployees()
      .then((employees) =>
        setDepartments([...new Set(employees.map((employee) => employee.department).filter(Boolean))].sort())
      )
      .catch(() => setDepartments([]));
  }, [load]);

  const setFilter = (key) => (event) => setFilters((current) => ({ ...current, [key]: event.target.value }));

  const clearFilters = () => {
    setFilters(EMPTY_FILTERS);
    load(EMPTY_FILTERS);
  };

  const exportParams = toParams(applied);

  return (
    <div>
      {/* Top Section: Filters (Left) and Actions (Right) */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "16px", marginBottom: "16px" }}>

        <div>
          <div className="filter-row">
            <label>Start <input type="date" value={filters.start_date} onChange={setFilter("start_date")} /></label>
            <label>End <input type="date" value={filters.end_date} onChange={setFilter("end_date")} /></label>
            <button className="btn-primary" onClick={() => load(filters)} disabled={loading}>
              <Search size={16} /> {loading ? "Loading…" : "Search"}
            </button>
            <button className="btn-secondary" onClick={clearFilters} disabled={loading}>
              <RotateCcw size={16} /> Clear filters
            </button>
          </div>

          <div className="filter-row">
            <div className="search-field">
              <Search size={15} />
              <input
                placeholder="Search by employee name"
                value={filters.search}
                onChange={setFilter("search")}
                onKeyDown={(event) => event.key === "Enter" && load(filters)}
              />
            </div>
            <select value={filters.department} onChange={setFilter("department")}>
              <option value="">All departments</option>
              {departments.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
            <select value={filters.status} onChange={setFilter("status")}>
              <option value="">All statuses</option>
              {STATUSES.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
            </select>
          </div>
        </div>

        <div className="action-row" style={{ margin: 0 }}>
          <a className="btn-secondary" href={exportCsvUrl(exportParams)}>
            <Download size={16} /> Download CSV
          </a>
          <a className="btn-secondary" href={exportXlsxUrl(exportParams)}>
            <Download size={16} /> Download XLSX
          </a>
          <button className="btn-secondary" onClick={() => window.print()}>
            <Printer size={16} /> Print
          </button>
        </div>
      </div>

      {error && <div className="alert alert-danger">Could not load attendance: {error}</div>}

      {/* Daily Hours Summary Table */}
      <h3 style={{ marginBottom: 8 }}>Daily Hours Summary</h3>
      <table className="data-table" style={{ marginBottom: 24 }}>
        <thead>
          <tr>
            <th>Employee ID</th><th>Employee Name</th><th>Department</th>
            <th>Date</th><th>Total Working Time</th><th>Total Outside Time</th>
          </tr>
        </thead>
        <tbody>
          {summary.map((s) => (
            <tr key={`${s.employee_id}-${s.date}`}>
              <td>{s.employee_id}</td><td>{s.name}</td><td>{s.department}</td>
              <td>{s.date}</td>
              <td>{workTime(s.total_work_seconds, s.total_work_hours)}</td>
              <td>{outsideTime(s.total_outside_seconds, s.total_outside_minutes)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {!error && summary.length === 0 && <p style={{ marginBottom: 24, color: "var(--text-muted)" }}>No summary data for this filter.</p>}

      {/* All Sessions / Logs Table */}
      <h3 style={{ marginBottom: 8 }}>All Check-In / Check-Out Logs</h3>
      <table className="data-table">
        <thead>
          <tr>
            <th>Employee ID</th><th>Employee Name</th><th>Department</th><th>Date</th>
            <th>Entry Camera</th><th>Entry Time</th><th>Exit Camera</th><th>Exit Time</th>
            <th>Status</th><th>Work Time</th><th>Outside Time Before Return</th>
          </tr>
        </thead>
        <tbody>
          {records.map((r) => (
            <tr key={r.attendance_id}>
              <td>{r.employee_id}</td><td>{r.name}</td><td>{r.department}</td><td>{r.date}</td>
              {/* Sessions recorded before cameras were stored show "—". */}
              <td>{r.camera_in || "—"}</td><td>{r.check_in || "—"}</td>
              <td>{r.camera_out || "—"}</td><td>{r.check_out || "—"}</td>
              <td>{r.status}</td>
              <td>{workTime(r.work_seconds, r.work_hours)}</td>
              <td>{outsideTime(r.outside_seconds, r.outside_minutes)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {!error && records.length === 0 && <p style={{ marginTop: "16px", color: "var(--text-muted)" }}>No attendance records for this filter.</p>}
    </div>
  );
}

export default AttendanceLog;
