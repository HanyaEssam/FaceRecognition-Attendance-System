import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart,
  ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import {
  ArrowLeft, CalendarDays, CheckCircle2, Clock3, Download, Edit3, Save,
  Trash2, TriangleAlert, UserRound, XCircle,
} from "lucide-react";
import {
  deleteEmployee, employeeAttendanceExportUrl,
  getEmployee, getEmployeeAttendance,
  getEmployeeInsights, updateEmployee,
} from "../api";
import { formatDurationMinutes, formatDurationSeconds } from "../utils/duration";

const DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const PIE_COLORS = { "On time": "#148A4A", Late: "#B4650A", Present: "#2A5CE0", Absent: "#C5301F" };

const formatDate = (value) => {
  const date = new Date(value);
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
};

const today = () => formatDate(new Date());

const getPreset = (preset) => {
  const end = new Date();
  const start = new Date(end);
  if (preset === "today") return { startDate: formatDate(start), endDate: formatDate(end) };
  if (preset === "week") start.setDate(end.getDate() - ((end.getDay() + 6) % 7));
  if (preset === "month") start.setDate(1);
  if (preset === "90days") start.setDate(end.getDate() - 89);
  return { startDate: formatDate(start), endDate: formatDate(end) };
};

const minutesToClockTime = (minutes) => {
  const safeMinutes = Number(minutes) || 0;
  const hours = Math.floor(safeMinutes / 60) % 24;
  const remainingMinutes = Math.round(safeMinutes % 60);
  return `${String(hours).padStart(2, "0")}:${String(
    remainingMinutes
  ).padStart(2, "0")}`;
};

function MetricCard({ label, value, detail, icon: Icon, tone = "accent" }) {
  return (
    <div className="stat-card profile-stat">
      <div className="stat-card-text">
        <span className="stat-label">{label}</span>
        <span className="stat-value">{value}</span>
        {detail && <span className="stat-detail">{detail}</span>}
      </div>
      <div className={`stat-icon metric-${tone}`}><Icon size={19} /></div>
    </div>
  );
}

function EmployeeProfile() {
  const { employeeId } = useParams();
  const navigate = useNavigate();
  const initialPeriod = getPreset("month");
  const [employee, setEmployee] = useState(null);
  const [form, setForm] = useState(null);
  const [insights, setInsights] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [startDate, setStartDate] = useState(initialPeriod.startDate);
  const [endDate, setEndDate] = useState(initialPeriod.endDate);
  const [activePreset, setActivePreset] = useState("month");
  const [tab, setTab] = useState("overview");
  const [editing, setEditing] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);
  const [error, setError] = useState(null);

  const params = useMemo(() => ({ start_date: startDate, end_date: endDate }), [startDate, endDate]);

  const loadAnalytics = useCallback(async () => {
    const [insightData, sessionData] = await Promise.all([
      getEmployeeInsights(employeeId, params),
      getEmployeeAttendance(employeeId, params),
    ]);
    setInsights(insightData);
    setSessions(sessionData);
  }, [employeeId, params]);

  useEffect(() => {
    getEmployee(employeeId)
      .then((employeeData) => {
        setEmployee(employeeData);
        setForm(employeeData);
      })
      .catch((requestError) => setError(requestError.response?.data?.detail || requestError.message));
  }, [employeeId]);

  useEffect(() => {
    setError(null);
    loadAnalytics().catch((requestError) => setError(requestError.response?.data?.detail || requestError.message));
  }, [loadAnalytics]);

  const applyPreset = (preset) => {
    const range = getPreset(preset);
    setStartDate(range.startDate);
    setEndDate(range.endDate);
    setActivePreset(preset);
  };

  const saveProfile = async () => {
    if (!form.name?.trim()) {
      setError("Employee name cannot be empty.");
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const payload = { ...form, embedding: undefined, id: undefined };
      await updateEmployee(employeeId, payload);
      const updated = await getEmployee(employeeId);
      setEmployee(updated);
      setForm(updated);
      setEditing(false);
      setMessage("Employee profile updated.");
      await loadAnalytics();
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message);
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    setBusy(true);
    try {
      await deleteEmployee(employeeId);
      navigate("/employees", { replace: true });
    } catch (requestError) {
      setError(requestError.response?.data?.detail || requestError.message);
      setBusy(false);
    }
  };

  const workingDays = new Set((form?.working_days || "0,1,2,3,4").split(",").map(Number));
  const toggleWorkingDay = (day) => {
    const next = new Set(workingDays);
    if (next.has(day)) next.delete(day); else next.add(day);
    setForm({ ...form, working_days: [...next].sort().join(",") });
  };

  const trendData = (insights?.daily || []).filter((day) => day.present).map((day) => ({
    ...day,
    day: day.date.slice(5),
    checkInMinutes: day.first_check_in ? Number(day.first_check_in.slice(0, 2)) * 60 + Number(day.first_check_in.slice(3, 5)) : null,
  }));
  const shiftMinutes = employee ? Number(employee.shift_start.slice(0, 2)) * 60 + Number(employee.shift_start.slice(3, 5)) : 0;
  const groupedData = (new Date(endDate) - new Date(startDate)) / 86400000 > 90 ? insights?.monthly : insights?.weekly;
  if (error && !employee) return <div className="alert alert-danger">{error}</div>;
  if (!employee || !form || !insights) return <p>Loading employee profile…</p>;

  return (
    <div className="employee-profile-page">
      <Link className="back-link" to="/employees"><ArrowLeft size={16} /> Back to employees</Link>

      <section className="profile-hero">
        <div className="profile-avatar"><UserRound size={34} /></div>
        <div className="profile-identity">
          <div className="profile-title-row">
            <h2>{employee.name}</h2>
          </div>
          <p>{employee.job_title || "No job title"} · {employee.department || "No department"}</p>
          <div className="profile-meta">
            <span>Employee #{employee.id}</span>
            <span><Clock3 size={14} /> {employee.shift_start}–{employee.shift_end}</span>
            <span><CalendarDays size={14} /> Hired {employee.hire_date || "—"}</span>
          </div>
        </div>
        <button className="btn-secondary" onClick={() => { setEditing(true); setTab("details"); }}><Edit3 size={16} /> Edit profile</button>
      </section>

      <div className="profile-tabs">
        {[["overview", "Attendance overview"], ["details", "Profile details"]].map(([value, label]) => (
          <button key={value} className={tab === value ? "profile-tab active" : "profile-tab"} onClick={() => setTab(value)}>{label}</button>
        ))}
      </div>

      {message && <div className="alert alert-success">{message}</div>}
      {error && <div className="alert alert-danger">{error}</div>}

      {tab === "overview" && (
        <>
          <section className="period-toolbar">
            <div className="preset-buttons">
              {["today", "week", "month", "90days"].map((preset) => (
                <button key={preset} className={activePreset === preset ? "period-button active" : "period-button"} onClick={() => applyPreset(preset)}>
                  {preset === "90days" ? "90 days" : preset[0].toUpperCase() + preset.slice(1)}
                </button>
              ))}
            </div>
            <div className="custom-dates">
              <label>From <input type="date" value={startDate} max={endDate} onChange={(event) => { setStartDate(event.target.value); setActivePreset("custom"); }} /></label>
              <label>To <input type="date" value={endDate} min={startDate} max={today()} onChange={(event) => { setEndDate(event.target.value); setActivePreset("custom"); }} /></label>
            </div>
            <div className="export-actions">
              <a className="btn-secondary" href={employeeAttendanceExportUrl(employeeId, "csv", params)}><Download size={15} /> CSV</a>
              <a className="btn-secondary" href={employeeAttendanceExportUrl(employeeId, "xlsx", params)}><Download size={15} /> XLSX</a>
            </div>
          </section>

          <div className="stat-grid profile-stat-grid">
            <MetricCard label="Attendance rate" value={`${insights.summary.attendance_rate}%`} detail="Based on scheduled weekdays" icon={CheckCircle2} tone="success" />
            <MetricCard label="Present days" value={insights.summary.present_days} detail={`${insights.summary.scheduled_days} scheduled days`} icon={CalendarDays} tone="accent" />
            <MetricCard label="Absent days" value={insights.summary.absent_days} detail="Scheduled weekdays only" icon={XCircle} tone="danger" />
            <MetricCard label="Total work time" value={insights.summary.total_work_seconds != null ? formatDurationSeconds(insights.summary.total_work_seconds) : formatDurationMinutes(insights.summary.total_work_hours != null ? insights.summary.total_work_hours * 60 : null)} detail={`${insights.summary.average_work_seconds != null ? formatDurationSeconds(insights.summary.average_work_seconds) : insights.summary.average_work_hours} average/day`} icon={Clock3} tone="teal" />
            <MetricCard label="Time outside" value={insights.summary.total_outside_seconds != null ? formatDurationSeconds(insights.summary.total_outside_seconds) : formatDurationMinutes(insights.summary.total_outside_minutes)} detail="Between exit and returned check-in" icon={Clock3} tone="warning" />
            <MetricCard label="On time / late" value={`${insights.summary.on_time_days} / ${insights.summary.late_days}`} detail={`${insights.summary.average_late_minutes} min avg. late`} icon={TriangleAlert} tone="warning" />
            <MetricCard label="Attendance streak" value={`${insights.summary.attendance_streak} days`} detail={`${insights.summary.missing_checkouts} missing check-outs`} icon={CheckCircle2} tone="success" />
          </div>

          <section className="chart-card heatmap-card">
            <h3>Attendance calendar</h3>
            <div className="heatmap-grid">
              {insights.daily.map((day) => (
                <div key={day.date} className={`heatmap-day heatmap-${day.status.replaceAll("_", "-")}`} title={`${day.date}: ${day.status}${day.work_hours != null ? `, ${day.work_hours} hours` : ""}`}>
                  <span>{day.date.slice(8)}</span><small>{day.date.slice(5, 7)}</small>
                </div>
              ))}
            </div>
            <div className="heatmap-legend"><span className="legend-on-time" /> On time <span className="legend-late" /> Late <span className="legend-absent" /> Absent <span className="legend-present" /> Present</div>
          </section>

          <div className="chart-row profile-chart-row">
            <div className="chart-card">
              <h3>Attendance distribution</h3>
              {insights.distribution.every((item) => !item.value) ? <p className="empty-state">No scheduled attendance data.</p> : (
                <ResponsiveContainer width="100%" height={280}>
                  <PieChart>
                    <Pie data={insights.distribution.filter((item) => item.value)} dataKey="value" nameKey="name" innerRadius={58} outerRadius={88} paddingAngle={3}>
                      {insights.distribution.filter((item) => item.value).map((item) => <Cell key={item.name} fill={PIE_COLORS[item.name]} />)}
                    </Pie>
                    <Tooltip /><Legend />
                  </PieChart>
                </ResponsiveContainer>
              )}
            </div>
            <div className="chart-card">
              <h3>Daily working hours</h3>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={insights.daily.slice(-31)}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="date" tickFormatter={(value) => value.slice(5)} tick={{ fontSize: 11 }} /><YAxis /><Tooltip />
                  <ReferenceLine
                    y={insights.daily[0]?.expected_hours || 0}
                    stroke="#8A93A2"
                    strokeDasharray="5 4"
                    label={{
                      value: `Scheduled hours (${insights.daily[0]?.expected_hours || 0}h)`,
                      position: "insideTopRight",
                      fill: "#5B6472",
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="work_hours" name="Work hours" fill="#10b981" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="chart-row profile-chart-row">
            <div className="chart-card">
              <h3>First check-in trend</h3>
              <ResponsiveContainer width="100%" height={280}>
                <LineChart data={trendData.slice(-31)}>
                  <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="day" tick={{ fontSize: 11 }} /><YAxis domain={["dataMin - 30", "dataMax + 30"]} tickFormatter={minutesToClockTime} />
                  <Tooltip formatter={(value) => minutesToClockTime(value)} /><ReferenceLine y={shiftMinutes} stroke="#B4650A" strokeDasharray="5 4" label="Shift" />
                  <Line type="monotone" dataKey="checkInMinutes" name="First check-in" stroke="#2A5CE0" strokeWidth={2} dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="chart-card">
              <h3>{groupedData === insights.monthly ? "Monthly" : "Weekly"} attendance</h3>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart data={groupedData || []}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="period" tick={{ fontSize: 11 }} /><YAxis allowDecimals={false} /><Tooltip /><Legend />
                  <Bar dataKey="on_time" name="On time" stackId="attendance" fill="#148A4A" /><Bar dataKey="present" name="Present" stackId="attendance" fill="#2A5CE0" /><Bar dataKey="late" name="Late" stackId="attendance" fill="#B4650A" /><Bar dataKey="absent" name="Absent" stackId="attendance" fill="#C5301F" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <section className="profile-section">
            <div className="section-heading"><div><h3>Attendance sessions</h3></div></div>
            <div className="table-scroll">
              <table className="data-table">
                <thead><tr><th>Date</th><th>Check in</th><th>Check out</th><th>Status</th><th>Work time</th><th>Outside before return</th><th>Exceptions</th></tr></thead>
                <tbody>
                  {sessions.map((session) => {
                    const day = insights.daily.find((item) => item.date === session.date);
                    return (
                      <tr key={session.attendance_id}>
                        <td>{session.date}</td><td>{session.check_in || "—"}</td><td>{session.check_out || "—"}</td>
                        <td><span className={`status-pill status-${session.status === "late" ? "warning" : "success"}`}>{session.status}</span></td>
                        <td>{session.work_seconds != null ? formatDurationSeconds(session.work_seconds) : formatDurationMinutes(session.work_hours != null ? session.work_hours * 60 : null)}</td><td>{session.outside_seconds != null ? formatDurationSeconds(session.outside_seconds) : formatDurationMinutes(session.outside_minutes)}</td><td>{day?.flags?.join(", ") || "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {sessions.length === 0 && <p className="empty-state">No attendance sessions in this period.</p>}
          </section>
        </>
      )}

      {tab === "details" && (
        <section className="profile-section">
          <div className="section-heading">
            <div><h3>Employee information</h3><p>Schedule settings are used to calculate absent days.</p></div>
            {!editing && <button className="btn-secondary" onClick={() => setEditing(true)}><Edit3 size={15} /> Edit</button>}
          </div>
          <div className="profile-grid">
            {[["name", "Full name"], ["department", "Department"], ["job_title", "Job title"], ["national_id", "National ID"], ["birth_date", "Birth date", "date"], ["address", "Address"], ["religion", "Religion"], ["shift_start", "Shift start", "time"], ["shift_end", "Shift end", "time"], ["hire_date", "Hire date", "date"], ["termination_date", "Termination date", "date"]].map(([key, label, type]) => (
              <label key={key}>{label}<input type={type || "text"} disabled={!editing} value={form[key] || ""} onChange={(event) => setForm({ ...form, [key]: event.target.value || null })} /></label>
            ))}
            <label>Gender<select disabled={!editing} value={form.gender || ""} onChange={(event) => setForm({ ...form, gender: event.target.value || null })}><option value="">—</option><option>Male</option><option>Female</option></select></label>
            <label>Marital status<input disabled={!editing} value={form.marital_status || ""} onChange={(event) => setForm({ ...form, marital_status: event.target.value || null })} /></label>
          </div>
          <div className="form-block"><span className="form-label">Scheduled working days</span><div className="weekday-picker">{DAY_NAMES.map((name, day) => <label key={name}><input type="checkbox" disabled={!editing} checked={workingDays.has(day)} onChange={() => toggleWorkingDay(day)} /> {name.slice(0, 3)}</label>)}</div></div>
          <label className="notes-field">Internal notes<textarea disabled={!editing} rows="4" value={form.notes || ""} onChange={(event) => setForm({ ...form, notes: event.target.value || null })} /></label>
          {editing && <div className="action-row"><button className="btn-primary" disabled={busy} onClick={saveProfile}><Save size={16} /> Save changes</button><button className="btn-secondary" onClick={() => { setForm(employee); setEditing(false); }}>Cancel</button></div>}
          <hr />
          <h3>Delete employee</h3>
          <label className="delete-confirm"><input type="checkbox" checked={confirmDelete} onChange={(event) => setConfirmDelete(event.target.checked)} /> I understand this permanently deletes {employee.name} and all associated attendance sessions.</label>
          <button className="btn-danger" disabled={!confirmDelete || busy} onClick={handleDelete}><Trash2 size={16} /> Delete employee</button>
        </section>
      )}

    </div>
  );
}

export default EmployeeProfile;
