import React from 'react';
import { Routes, Route, Link, Navigate } from 'react-router-dom';

import Home from './pages/Home';
import About from './pages/About';
import Login from './pages/Login';
import Modules from './pages/Modules';
import Header from './components/Header';
import Disclaimer from './components/Disclaimer';

import { MODULES } from './modules';
import { isAuthed } from './api/client';

function RequireAuth({ children }) {
  return isAuthed() ? children : <Navigate to="/login" replace />;
}

export default function App() {
  return (
    <div className="app">
      <Header />
      <Disclaimer />
      <main className="app-main">
        <Routes>
          {/* Platform shell routes */}
          <Route path="/" element={<Home />} />
          <Route path="/login" element={<Login />} />
          <Route path="/about" element={<About />} />
          <Route path="/modules" element={<RequireAuth><Modules /></RequireAuth>} />

          {/* Mounted modules — each owns everything under its own path. */}
          {MODULES.filter((m) => m.status === 'live' && m.component).map((m) => {
            const ModuleApp = m.component;
            return (
              <Route
                key={m.id}
                path={`${m.path}/*`}
                element={<RequireAuth><ModuleApp /></RequireAuth>}
              />
            );
          })}

          {/* Anything else → modules directory if signed-in, home otherwise. */}
          <Route path="*" element={<Navigate to={isAuthed() ? '/modules' : '/'} replace />} />
        </Routes>
      </main>
      <footer className="app-footer">
        <Link to="/about">About</Link>
        <span>&copy; Tessera — clinical decision support, not a medical device</span>
      </footer>
    </div>
  );
}
