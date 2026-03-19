import { Routes, Route, Navigate } from "react-router";
import HomePage from "./app/routes/HomePage";
import UploadPage from "./app/routes/UploadPage";
import ProcessingPage from "./app/routes/ProcessingPage";
import ResultPage from "./app/routes/ResultPage";
import HistoryPage from "./app/routes/HistoryPage";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<HomePage />} />
      <Route path="/upload" element={<UploadPage />} />
      <Route path="/processing" element={<ProcessingPage />} />
      <Route path="/result/:id" element={<ResultPage />} />
      <Route path="/history" element={<HistoryPage />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}