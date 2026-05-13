import React from 'react';
import { Routes, Route, Link, Navigate } from 'react-router-dom';
import Home from './pages/Home';
import Detect from './pages/Detect';
import About from './pages/About';
import Login from './pages/Login';
import History from './pages/History';
import Sessions from './pages/Sessions';
import SessionRecord from './pages/SessionRecord';
import SessionDetail from './pages/SessionDetail';
import Clients from './pages/Clients';
import ClientDetail from './pages/ClientDetail';
import Header from './components/Header';
import Disclaimer from './components/Disclaimer';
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
          <Route path="/" element={<Home />} />
          <Route path="/login" element={<Login />} />
          <Route path="/about" element={<About />} />
          <Route path="/detect" element={<RequireAuth><Detect /></RequireAuth>} />
          <Route path="/history" element={<RequireAuth><History /></RequireAuth>} />
          <Route path="/clients" element={<RequireAuth><Clients /></RequireAuth>} />
          <Route path="/clients/:id" element={<RequireAuth><ClientDetail /></RequireAuth>} />
          <Route path="/sessions" element={<RequireAuth><Sessions /></RequireAuth>} />
          <Route path="/sessions/new" element={<RequireAuth><SessionRecord /></RequireAuth>} />
          <Route path="/sessions/:id" element={<RequireAuth><SessionDetail /></RequireAuth>} />
        </Routes>
      </main>
      <footer className="app-footer">
        <Link to="/about">About</Link>
        <span>&copy; Tessera — clinical decision support, not a medical device</span>
      </footer>
    </div>
  );
}
