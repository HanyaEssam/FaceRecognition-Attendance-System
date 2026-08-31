import { BrowserRouter, Routes, Route } from "react-router-dom";

import Layout from "./components/Layout";
import Dashboard from "./pages/Dashboard";
import CheckInOut from "./pages/CheckInOut";
import Kiosk from "./pages/kiosk";
import Employees from "./pages/Employees";
import EmployeeProfile from "./pages/EmployeeProfile";
import AddEmployee from "./pages/AddEmployee";
import Visitors from "./pages/Visitors";
import AttendanceLog from "./pages/AttendanceLog";
import Settings from "./pages/Settings";
import PlateDetection from "./pages/PlateDetection";
import PlateLogs from "./pages/PlateLogs";

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Dashboard />} />

          <Route
            path="checkin"
            element={<CheckInOut />}
          />

          <Route
            path="kiosk"
            element={<Kiosk />}
          />

          <Route
            path="employees"
            element={<Employees />}
          />

          <Route
            path="employees/:employeeId"
            element={<EmployeeProfile />}
          />

          <Route
            path="add-employee"
            element={<AddEmployee />}
          />

          <Route
            path="visitors"
            element={<Visitors />}
          />

          <Route
            path="attendance"
            element={<AttendanceLog />}
          />

          <Route
            path="plates"
            element={<PlateDetection />}
          />

          <Route path="plates/logs" element={<PlateLogs />} />

          <Route
            path="settings"
            element={<Settings />}
          />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
