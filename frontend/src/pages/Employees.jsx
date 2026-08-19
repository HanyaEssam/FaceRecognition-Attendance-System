import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Search, UserRound } from "lucide-react";
import { getEmployees } from "../api";

function Employees() {
  const [employees, setEmployees] = useState([]);
  const [search, setSearch] = useState("");
  const [deptFilter, setDeptFilter] = useState("");
  const [error, setError] = useState(null);
  const navigate = useNavigate();

  useEffect(() => {
    getEmployees().then(setEmployees).catch((requestError) => setError(requestError.message));
  }, []);

  const departments = [...new Set(employees.map((employee) => employee.department).filter(Boolean))];
  const filtered = employees.filter((employee) => {
    const matchesSearch = !search || employee.name.toLowerCase().includes(search.toLowerCase());
    return matchesSearch && (!deptFilter || employee.department === deptFilter);
  });

  return (
    <div>
      <div className="filter-row">
        <div className="search-field">
          <Search size={15} />
          <input
            placeholder="Search by employee name"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>
        <select value={deptFilter} onChange={(event) => setDeptFilter(event.target.value)}>
          <option value="">All departments</option>
          {departments.map((department) => <option key={department} value={department}>{department}</option>)}
        </select>
      </div>

      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th><th>Name</th><th>Department</th><th>Job Title</th>
              <th>Shift Start</th><th>Status</th><th aria-label="Actions" />
            </tr>
          </thead>
          <tbody>
            {filtered.map((employee) => (
              <tr key={employee.id} onClick={() => navigate(`/employees/${employee.id}`)}>
                <td>{employee.id}</td><td>{employee.name}</td><td>{employee.department}</td>
                <td>{employee.job_title || "—"}</td><td>{employee.shift_start}</td>
                <td><span className={`status-pill ${employee.employee_status === "blacklist" ? "status-danger" : "status-success"}`}>{employee.employee_status}</span></td>
                <td>
                  <button
                    className="btn-link"
                    onClick={(event) => { event.stopPropagation(); navigate(`/employees/${employee.id}`); }}
                  >
                    <UserRound size={15} /> View profile
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {filtered.length === 0 && !error && <p className="empty-state">No employees match these filters.</p>}
      {error && <div className="alert alert-danger">Could not load employees: {error}</div>}
    </div>
  );
}

export default Employees;
