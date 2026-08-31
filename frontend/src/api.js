import axios from "axios";

const API_BASE_URL = (
  import.meta.env.VITE_API_URL ||
  "http://localhost:8000/api"
).replace(/\/+$/, "");

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

export const getEmployees = () =>
  api.get("/employees").then((response) => response.data);

export const getEmployee = (id) =>
  api.get(`/employees/${id}`).then((response) => response.data);

export const createEmployee = (payload) =>
  api.post("/employees", payload).then((response) => response.data);

export const updateEmployee = (id, payload) =>
  api
    .put(`/employees/${id}`, payload)
    .then((response) => response.data);

export const deleteEmployee = (id) =>
  api
    .delete(`/employees/${id}`)
    .then((response) => response.data);

export const getEmployeeAttendance = (id, params = {}) =>
  api.get(`/employees/${id}/attendance`, { params }).then((response) => response.data);

export const getEmployeeInsights = (id, params = {}) =>
  api.get(`/employees/${id}/attendance/insights`, { params }).then((response) => response.data);

export const employeeAttendanceExportUrl = (id, format, params = {}) => {
  const query = new URLSearchParams(
    Object.entries(params).filter(([, value]) => value)
  ).toString();
  return `${API_BASE_URL}/employees/${id}/attendance/export/${format}${query ? `?${query}` : ""}`;
};

export const checkIn = (payload) =>
  api
    .post("/checkin", payload)
    .then((response) => response.data);

/*
IMPORTANT:

API_BASE_URL already ends with /api.

Example:
https://your-backend.onrender.com/api

Therefore, use "/kiosk/scan" here, not "/api/kiosk/scan".
*/
export const kioskScan = (payload) =>
  api
    .post("/kiosk/scan", payload)
    .then((response) => response.data);

export const getAttendance = (params = {}) => 
  api
    .get("/attendance", { params })
    .then(r => r.data);

export const getAttendanceSummary = (params = {}) => 
  api
    .get("/attendance/summary", { params })
    .then(r => r.data);

export const exportCsvUrl = () =>
  `${API_BASE_URL}/attendance/export/csv`;

export const exportXlsxUrl = () =>
  `${API_BASE_URL}/attendance/export/xlsx`;

export const getVisitors = (params = {}) =>
  api
    .get("/visitors", { params })
    .then((response) => response.data);

export const getVisitor = (visitorId) =>
  api
    .get(`/visitors/${visitorId}`)
    .then((response) => response.data);

export const scanVisitorNationalId = (formData) =>
  api
    .post("/visitors/national-id/scan", formData)
    .then((response) => response.data);

export const updateVisitorIdentity = (visitorId, payload) =>
  api
    .put(`/visitors/${visitorId}/identity`, payload)
    .then((response) => response.data);

const visitorExportUrl = (format, params = {}) => {
  const query = new URLSearchParams(
    Object.entries(params).filter(([, value]) => value)
  ).toString();
  return `${API_BASE_URL}/visitors/export/${format}${query ? `?${query}` : ""}`;
};

export const exportVisitorsCsvUrl = (params = {}) =>
  visitorExportUrl("csv", params);

export const exportVisitorsXlsxUrl = (params = {}) =>
  visitorExportUrl("xlsx", params);

export const getDashboardStats = () =>
  api
    .get("/dashboard/stats")
    .then((response) => response.data);

export const getDashboardPresence = () =>
  api
    .get("/dashboard/presence")
    .then((response) => response.data);

export const detectLicensePlates = (file) => {
  const formData = new FormData();
  formData.append("file", file);
  return api
    .post("/plates/detect", formData, { timeout: 180000 })
    .then((response) => response.data);
};

export const getPlateLogs = (params = {}) =>
  api.get("/plates/logs", { params }).then((response) => response.data);

export const getPlateLogImageUrl = (carId) =>
  `${API_BASE_URL}/plates/logs/${carId}/image`;

export const plateLogsExportUrl = (format, params = {}) => {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value)).toString();
  return `${API_BASE_URL}/plates/logs/export/${format}${query ? `?${query}` : ""}`;
};

export const getVisitorPhotoUrl = (visitorId) => api.get(`/visitors/${visitorId}/photo-url`).then(r => r.data);

export const getVisitorNationalIdPhotoUrl = (visitorId) =>
  api
    .get(`/visitors/${visitorId}/national-id-photo-url`)
    .then((response) => response.data);
