import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { getDashboardPresence, getDashboardStats } from "../api";
import {
  Users,
  UserCheck,
  UserX,
  Contact,
  Clock,
  AlertTriangle,
  TriangleAlert,
  LogOut,
  RefreshCw,
} from "lucide-react";

function StatCard({ label, value, icon: Icon, tone }) {
  const tones = {
    accent: { bg: "var(--accent-soft)", fg: "var(--accent)" },
    success: { bg: "var(--success-soft)", fg: "var(--success)" },
    danger: { bg: "var(--danger-soft)", fg: "var(--danger)" },
    teal: { bg: "var(--teal-soft)", fg: "var(--teal)" },
    warning: { bg: "var(--warning-soft)", fg: "var(--warning)" },
  };
  const t = tones[tone] || tones.accent;
  return (
    <div className="stat-card">
      <div className="stat-card-text">
        <span className="stat-label">{label}</span>
        <span className="stat-value">{value}</span>
      </div>
      <div className="stat-icon" style={{ background: t.bg, color: t.fg }}>
        <Icon size={19} strokeWidth={2} />
      </div>
    </div>
  );
}

function Dashboard() {
  const [stats, setStats] = useState(null);
  const [presence, setPresence] = useState(null);
  const [presenceFilter, setPresenceFilter] = useState("all");
  const [error, setError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);

  const loadDashboard = useCallback(async () => {
    setRefreshing(true);
    try {
      const [statsData, presenceData] = await Promise.all([
        getDashboardStats(),
        getDashboardPresence(),
      ]);
      setStats(statsData);
      setPresence(presenceData);
      setError(null);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
    const refreshInterval = window.setInterval(loadDashboard, 30000);
    return () => window.clearInterval(refreshInterval);
  }, [loadDashboard]);

  if (error) {
    return (
      <div className="alert alert-danger">
        <AlertTriangle size={16} /> Could not load dashboard: {error}
      </div>
    );
  }
  if (!stats || !presence) return <p>Loading…</p>;

  const visibleEmployees = presence.employees.filter((employee) => (
    presenceFilter === "all"
      ? employee.presence !== "off_schedule"
      : employee.presence === presenceFilter
  ));

  const presenceLabels = {
    inside: "Inside",
    outside: "Outside",
    not_arrived: "Not arrived",
    checked_out: "Checked out",
    off_schedule: "Off schedule",
  };

  const presenceTones = {
    inside: "status-success",
    outside: "status-warning",
    not_arrived: "status-danger",
    checked_out: "status-info",
    off_schedule: "status-neutral",
  };

  return (
    <div>
      <section className="live-presence-section">
        <div className="section-heading live-presence-heading">
          <div>
            <h2>Live presence</h2>
            <p>
              Updated {presence.generated_at.replace("T", " ")} · refreshes every 30 seconds
            </p>
          </div>
          <button className="btn-secondary" disabled={refreshing} onClick={loadDashboard}>
            <RefreshCw className={refreshing ? "spin" : ""} size={16} />
            {refreshing ? "Refreshing" : "Refresh now"}
          </button>
        </div>

        <div className="stat-grid live-presence-grid">
          <StatCard label="Inside now" value={presence.counts.inside} icon={UserCheck} tone="success" />
          <StatCard label="Outside now" value={presence.counts.outside} icon={Clock} tone="warning" />
          <StatCard label="Not arrived" value={presence.counts.not_arrived} icon={UserX} tone="danger" />
          <StatCard label="Checked out" value={presence.counts.checked_out} icon={LogOut} tone="teal" />
        </div>

        <div className="presence-roster chart-card">
          <div className="section-heading presence-roster-heading">
            <div>
              <h3>Today’s employee roster</h3>
              <p>{presence.counts.off_schedule} employees are off schedule today.</p>
            </div>
            <select value={presenceFilter} onChange={(event) => setPresenceFilter(event.target.value)}>
              <option value="all">All scheduled employees</option>
              <option value="inside">Inside</option>
              <option value="outside">Outside</option>
              <option value="not_arrived">Not arrived</option>
              <option value="checked_out">Checked out</option>
              <option value="off_schedule">Off schedule</option>
            </select>
          </div>

          <div className="table-scroll">
            <table className="data-table presence-table">
              <thead>
                <tr>
                  <th>Employee</th><th>Department</th><th>Presence</th>
                  <th>Last check in</th><th>Last check out</th><th>Shift</th>
                </tr>
              </thead>
              <tbody>
                {visibleEmployees.map((employee) => (
                  <tr key={employee.employee_id}>
                    <td><Link to={`/employees/${employee.employee_id}`}>{employee.name}</Link></td>
                    <td>{employee.department || "—"}</td>
                    <td><span className={`status-pill ${presenceTones[employee.presence]}`}>{presenceLabels[employee.presence]}</span></td>
                    <td>{employee.last_check_in || "—"}</td>
                    <td>{employee.last_check_out || "—"}</td>
                    <td>{employee.shift_start || "—"}–{employee.shift_end || "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {visibleEmployees.length === 0 && <p className="empty-state">No employees in this presence state.</p>}
        </div>
      </section>

      <div className="stat-grid">
        <StatCard label="Active employees" value={stats.total_employees} icon={Users} tone="accent" />
        <StatCard label="Attended today" value={stats.attended_today} icon={UserCheck} tone="success" />
        <StatCard label="Absent today" value={stats.absent_today} icon={UserX} tone="danger" />
        <StatCard label="Visitors today" value={stats.visitors_today} icon={Contact} tone="teal" />
      </div>

      <div className="stat-grid" style={{ marginTop: 14 }}>
        <StatCard label="On-time % (all-time)" value={`${stats.on_time_pct}%`} icon={Clock} tone="accent" />
        <StatCard label="Late % (all-time)" value={`${stats.late_pct}%`} icon={TriangleAlert} tone="warning" />
        <StatCard label="Total visitors (all-time)" value={stats.total_visitors_all_time} icon={Contact} tone="teal" />
      </div>

      <div className="chart-row">
        <div className="chart-card">
          <h3>Most attending employees (days attended)</h3>
          {stats.top_attendees.length === 0 ? <p>No data yet.</p> : (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={stats.top_attendees}>
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} />
                <Tooltip />
                <Bar dataKey="count" fill="#2A5CE0" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>

        <div className="chart-card">
          <h3>Most attending by work hours</h3>
          {stats.top_by_hours.length === 0 ? <p>No completed check-outs yet.</p> : (
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={stats.top_by_hours}>
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis />
                <Tooltip />
                <Bar dataKey="hours" fill="#148A4A" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </div>
      </div>

      <div className="chart-card" style={{ marginTop: 16 }}>
        <h3>Attended days by department</h3>
        {stats.by_department.length === 0 ? <p>No data yet.</p> : (
          <div className="dept-grid">
            {stats.by_department.map((d) => (
              <div key={d.department} className="dept-tile">
                <div className="dept-count">{d.count}</div>
                <div className="dept-name">{d.department}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default Dashboard;
