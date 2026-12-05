import { NavLink, Navigate, Route, Routes } from "react-router";

import { API_URL } from "./api/client";
import { AskPage } from "./pages/AskPage";
import { AssistantPage } from "./pages/AssistantPage";
import { CatalogPage } from "./pages/CatalogPage";
import { DraftsPage } from "./pages/DraftsPage";
import { UploadPage } from "./pages/UploadPage";

const NAV = [
  { to: "/assistant", label: "Assistant" },
  { to: "/ask", label: "Ask" },
  { to: "/upload", label: "Upload listing" },
  { to: "/drafts", label: "Drafts" },
  { to: "/catalog", label: "Catalog" },
];

export function App() {
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center gap-4 px-4 py-3">
          <NavLink to="/" className="flex items-center gap-2 font-semibold text-teal-800">
            <img src="/favicon.svg" alt="" className="h-6 w-6" /> MartMind
          </NavLink>
          <nav aria-label="Main" className="-mx-1 flex gap-1 overflow-x-auto text-sm">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  `whitespace-nowrap rounded-md px-3 py-1.5 ${isActive ? "bg-teal-50 font-medium text-teal-900" : "text-slate-600 hover:bg-slate-100"}`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-6">
        <Routes>
          <Route path="/" element={<Navigate to="/assistant" replace />} />
          <Route path="/assistant" element={<AssistantPage />} />
          <Route path="/ask" element={<AskPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/drafts" element={<DraftsPage />} />
          <Route path="/catalog" element={<CatalogPage />} />
          <Route path="*" element={<p className="text-sm text-slate-600">Page not found.</p>} />
        </Routes>
      </main>
      <footer className="mx-auto max-w-6xl px-4 pb-6 text-xs text-slate-400">API: {API_URL}</footer>
    </div>
  );
}
